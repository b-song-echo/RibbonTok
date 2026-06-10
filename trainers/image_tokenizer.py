import torch
import  torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from accelerate import Accelerator

from models.image_tokenizer import ImageTokenizer
from utils.config import (
	ImageTokenizerConfig,
	ImageTokenizerOptimConfig,
)
from utils.tensor_ops import (
	fitted_center_crop_resize,
	pad_to_be_divisible_by,
	img_01_to_m1p1,
	pil_to_tensor_01,
	batch_to_list,
	list_to_batch
)
from utils.train_and_eval import (
	set_require_grad,
	count_params,
	AutoTimer,
	scaled_lr,
	maybe_log_metric
)
from utils.save_and_load import (
	save_pt, load_pt,
	save_dict, load_dict,
	get_state_dict, set_state_dict
)
from utils import clamp



class ImageTokenizerTrainer():
	def __init__(
		self, model_cfg: ImageTokenizerConfig,
		optim_cfg: ImageTokenizerOptimConfig,
	):
		self.optim_cfg = optim_cfg
		self.model = ImageTokenizer(model_cfg)
		# by default, freeze all pretrained weights
		self.model.train()
		set_require_grad(False, self.model)
		set_require_grad(True, *self.model.custom_modules)

		# optionally unfreeze some modules
		if optim_cfg.unfreeze_vae:
			set_require_grad(True, self.model.vae)
		if optim_cfg.unfreeze_encoder:
			set_require_grad(True, self.model.encoder)
		if optim_cfg.unfreeze_decoder:
			set_require_grad(True, self.model.decoder)
		
		# create groups
		def train_params(model):
			return [p for p in model.parameters() if p.requires_grad]
		vae_p = train_params(self.model.vae)
		encoder_p = train_params(self.model.encoder)
		decoder_p = train_params(self.model.decoder)
		all_p = train_params(self.model)
		exclude = set(map(id, vae_p + encoder_p + decoder_p))
		other_p = [p for p in all_p if id(p) not in exclude]
		base_lr = optim_cfg.lr_per_sample
		vae_lr = base_lr * optim_cfg.vae_lr_scale
		vae_g = [{'params': vae_p, 'lr': vae_lr}] if vae_p else []
		encoder_lr = base_lr * optim_cfg.encoder_lr_scale
		encoder_g = [{'params': encoder_p, 'lr': encoder_lr}] if encoder_p else []
		decoder_lr = base_lr * optim_cfg.decoder_lr_scale
		decode_g = [{'params': decoder_p, 'lr': decoder_lr}] if decoder_p else []
		others_g = [{'params': other_p, 'lr': base_lr}] if other_p else []
		self.optim = AdamW(
			vae_g + encoder_g + decode_g + others_g,
			betas=optim_cfg.optim_betas,
			weight_decay=self.optim_cfg.optim_weight_decay
		)
	
	def prepare_all(self, acc, summarize=True):
		if summarize and acc.is_main_process:
			print('parameters count:')
			total_c = count_params(self.model)[0]
			vae_c = count_params(self.model.vae)[0]
			print(f'  vae: {vae_c}')
			encoder_c = count_params(self.model.encoder)[0]
			print(f'  encoder: {encoder_c}')
			decoder_c = count_params(self.model.decoder)[0]
			print(f'  decoder: {decoder_c}')
			others_c = total_c - encoder_c - decoder_c - vae_c
			print(f'  others: {others_c}')
		self.model, self.optim = acc.prepare(self.model, self.optim)
	
	def load_pretrained(self, path):
		set_state_dict(self.model, load_pt(path))

	def load_ckpt(self, dir, model_ema=None):
		model_sd = load_pt(f'{dir}/model.pt')
		optim_sd = load_pt(f'{dir}/optim.pt')
		set_state_dict(self.model, model_sd, self.optim, optim_sd)
		if model_ema:
			model_ema.update(load_pt(f'{dir}/model_ema.pt') or {})
		return load_dict(f'{dir}/meta.json')['step']
	
	def unwrap_save_ckpt(self, dir, acc, step, model_ema=None):
		model_sd, optim_sd = get_state_dict(self.model, self.optim)
		if acc.is_main_process:
			save_pt(f'{dir}/model.pt', model_sd)
			save_pt(f'{dir}/optim.pt', optim_sd)
			save_dict(f'{dir}/meta.json', {'step': step}, mode='w')
		if model_ema and acc.is_main_process:
			save_pt(f'{dir}/model_ema.pt', model_ema())
		acc.wait_for_everyone()
	
	def unwrap_update_ema(self, acc, model_ema):
		model_sd = get_state_dict(self.model)
		if acc.is_main_process:
			model_ema.update(model_sd)
		acc.wait_for_everyone()
	
	def _reduce_across_res(self, _loss_):
		w00 = self.optim_cfg.img0_loss_weight
		w10 = self.optim_cfg.img1_loss_weight
		w11 = self.optim_cfg.img2_loss_weight
		weights = [w00, w10, w11]
		return sum(l * w for l, w in zip(_loss_, weights))
	
	def train_step(
		self, acc: Accelerator, batch, img_size,
		data_aug, latents_sample,
		downsample_scale, drop_tokens_ratio, ste_dropout,
		force_same_ids_across_res, vq_temp,
		lr_scale=1.0, log=None
	):
		timer = AutoTimer()
		with torch.no_grad():
			# pil to tensor, stack to form a batched tensor
			img0 = torch.stack([pil_to_tensor_01(
				img, device=acc.device, resize=img_size,
				crop_ratio=0.8 if data_aug else 1.0,
				crop_centered=not data_aug, random_hflip=data_aug
			) for img in batch['jpg']], dim=0)
			# multi-resolution, forming a triplet: img0, img1, img2
			imgs = [img0]
			_, _, h0, w0 = img0.size()
			if downsample_scale > 0:
				h1 = clamp(int(h0 * downsample_scale), lower=1)
				w1 = clamp(int(w0 * downsample_scale), lower=1)
				# img1 has less logical and physical pixels than img0
				img1 = fitted_center_crop_resize(img0, h1, w1, mode='area')
				# img2 has the same logical pixels as img1,
				# and the same physical pixels as img0
				img2 = fitted_center_crop_resize(img1, h0, w0, mode='nearest')
				imgs += [img1, img2]
				
			# note: names with a leading and trailing underscore represent a list,
			# for example, _x_ is a list of x of one or three resolutions,
			# they are processed via for loops, whose losses are reduced at the end.
			model = acc.unwrap_model(self.model)
			p = model.image_patch_size
			_img_ = [pad_to_be_divisible_by(img, p) for img in imgs]
			_x_ = [img_01_to_m1p1(img) for img in _img_]
			# intuitively, logical pixels carry actual information,
			# on the other hand, physical pixels >= logical pixels,
			# and only affect how the information is displayed
			_n_tok_ = [model.get_num_tokens(*x.size()[-2:]) for x in _x_]
			for i in range(1, len(_x_), 2):
				# same logical pixels has the same number of tokens
				# regradless of their physical pixels
				_n_tok_[i + 1] = _n_tok_[i]
		
		with acc.accumulate(self.model):
			model = acc.unwrap_model(self.model)
			with acc.autocast():					
				_z0_, _embs_, _logits_ = [], [], []
				for x, n_tok in zip(_x_, _n_tok_):
					data = {model.image_read_key: batch_to_list(x)}
					model.vae.sample_posterior = latents_sample
					data = model.vae.encode(data)
					z0 = list_to_batch(data[model.latents_write_key])
					_z0_.append(z0)

					data[model.register_sizes_key] = [n_tok] * len(z0)
					data = model.encoder(data)
					embs = list_to_batch(data[model.encoder_out_key])
					embs = model.pre_proj(embs)
					embs, logits = model.quantizer(embs)
					_embs_.append(embs)
					_logits_.append(logits)

				# optional multi-res constraint
				if force_same_ids_across_res:
					# force to map to the same ids across resolutions
					logits_common = torch.zeros_like(_logits_[0])
					div = torch.zeros_like(_logits_[0])
					for n_tok, logits in zip(_n_tok_, _logits_):
						logits_common[:, :n_tok] += logits[:, :n_tok]; div[:, :n_tok] += 1.0
					# logits across resolutions are averaged to sample ids,
					# which are pushed towards the same codebook embeddings
					logits_common /= div
					_logits_ = [logits_common[:, :n_tok] for n_tok in _n_tok_]
				
				_quants_, _vq_entropy_loss_ = [], []
				_vq_codebook_loss_, _vq_commit_loss_ = [], []
				for embs, logits in zip(_embs_, _logits_):
					p = (logits / vq_temp).softmax(dim=-1)
					# ids are sampled during training
					ids = p.flatten(0, -2).multinomial(1).view(*p.size()[:-1])
					quants = model.quantizer.lookup(ids)
					if model.quantizer.use_ema:
						# update codebook embeddings based on embs
						model.quantizer.ema_update(embs.detach(), ids)
					elif self.optim_cfg.vq_codebook_loss_weight > 0:
						# codebook loss, pushes codebook embeddings towards embs
						_vq_codebook_loss_.append(F.mse_loss(embs.detach(), quants))
					if self.optim_cfg.vq_entropy_loss_weight > 0:
						# reduce sample entropy, encourages confident assignment 
						e1 = (-p * (p + 1e-8).log()).sum(dim=-1).mean()
						# increase codebook entropy, encourages max usage
						avg_p = p.flatten(0, -3).mean(dim=0)
						e2 = (-avg_p * (avg_p + 1e-8).log()).sum(dim=-1).mean()
						_vq_entropy_loss_.append(e1 - e2)
					if self.optim_cfg.vq_commit_loss_weight > 0:
						# commit loss, pushes ViT output towards codebook embeddings
						_vq_commit_loss_.append(F.mse_loss(embs, quants.detach()))
					# straight through estimation with dropout
					ste_gate = 1 -  ste_dropout.view(-1, 1, 1).float()
					quants = embs + (quants - embs).detach() * ste_gate
					quants = model.post_proj(quants)
					_quants_.append(quants)
				
				_diff_loss_ = []
				for z0, quants in zip(_z0_, _quants_):
					data = {model.latents_write_key: batch_to_list(z0)}
					data = model.flow_matching(data)
					noise = list_to_batch(data[model.noise_key])

					data[model.pipeline_latents_key] = batch_to_list(quants)
					data = model.decoder(data)
					pred = list_to_batch(data[model.decoder_reconst_key])
					diff_loss = F.mse_loss(pred, noise - z0)
					_diff_loss_.append(diff_loss)

				# loss reduction
				total_loss = 0.0
				vq_w = self.optim_cfg.vq_loss_weight
				vq_entropy_loss = self._reduce_across_res(_vq_entropy_loss_) \
					* self.optim_cfg.vq_entropy_loss_weight * vq_w
				total_loss += vq_entropy_loss
				vq_codebook_loss = self._reduce_across_res(_vq_codebook_loss_) \
					* self.optim_cfg.vq_codebook_loss_weight * vq_w
				total_loss += vq_codebook_loss
				vq_commit_loss = self._reduce_across_res(_vq_commit_loss_) \
					* self.optim_cfg.vq_commit_loss_weight * vq_w
				total_loss += vq_commit_loss   
				diff_loss = self._reduce_across_res(_diff_loss_) \
					* self.optim_cfg.diff_loss_weight
				total_loss += diff_loss
				
			# backward process
			acc.backward(total_loss)
			if acc.sync_gradients:
				params = [p for p in self.model.parameters() if p.requires_grad]
				norm = acc.clip_grad_norm_(params, self.optim_cfg.grad_clip_norm)
				if log is not None: log['grad_norm'] = norm.item()
				global_bs = acc.num_processes * img0.size(0) \
					* acc.gradient_accumulation_steps
				with scaled_lr(self.optim, scale=lr_scale * global_bs):
					self.optim.step()
					self.optim.zero_grad()
		
		if log is not None:
			maybe_log_metric(log, 'vq_entropy_loss', vq_entropy_loss)
			maybe_log_metric(log, 'vq_codebook_loss', vq_codebook_loss)
			maybe_log_metric(log, 'vq_commit_loss', vq_commit_loss)
			maybe_log_metric(log, 'diff_loss', diff_loss)
		acc.wait_for_everyone()
