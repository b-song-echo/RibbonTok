import os
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum

from flextok.flextok_wrapper import FlexTokFromHub
from flextok.model.postprocessors.heads import LinearHead
from flextok.model.preprocessors.linear import LinearLayer

from utils import clamp
from utils.tensor_ops import batch_to_list, list_to_batch
from utils.config import ImageTokenizerConfig
from models import Projector, PerSlotLinear



class CodebookQuantizer(nn.Module):
	def __init__(
		self, vocab_size, dim, normalized=True,
		use_ema=False, ema_decay=0.99, ema_eps=1e-5
	):
		super().__init__()
		self.vocab_size = vocab_size
		self.normalized = normalized
		self.use_ema = use_ema
		self.ema_decay = ema_decay
		self.ema_eps = ema_eps
		# never directly access embed outside the class
		embed = torch.randn(vocab_size, dim)
		embed = F.normalize(embed, dim=-1) if normalized else embed
		self.embed = nn.Buffer(embed) if use_ema else nn.Parameter(embed)
		self.scale = nn.Parameter(torch.tensor(1.0))
		if self.use_ema:
			self.ema_embed_sum = nn.Buffer(self.embed.clone())
			self.ema_cluster_size = nn.Buffer(torch.ones(vocab_size))
	
	def forward(self, x):
		e = self.embed
		# optionally normalize input and codebook embeddings
		x = F.normalize(x, dim=-1) if self.normalized else x
		e = F.normalize(e, dim=-1) if self.normalized else e
		x, e = x * self.scale, e * self.scale
		# compute logits: resemblence in embedding space
		# if normalized: dot product, in [-scale, scale]
		# if not normalized: minus l2 distance, in [-inf, 0]
		a2 = None if self.normalized else x.pow(2).sum(dim=-1, keepdim=True)
		b2 = None if self.normalized else e.pow(2).sum(dim=-1)
		ab = einsum(x, e, '... d, v d -> ... v')
		logits = ab if self.normalized else (2 * ab - a2 - b2)
		# return optionally normalized input, and computed logits
		return x, logits
	
	def lookup(self, ids):
		# get codebook embeddings from indices
		ids[ids < 0] = 0
		out = self.embed[ids]
		return F.normalize(out, dim=-1) if self.normalized else out
	
	@torch.no_grad()
	def ema_update(self, x, ids):
		if not self.use_ema:
			return
		x, ids = x.flatten(0, -2), ids.flatten(0, -1)
		mask = ids >= 0; x, ids = x[mask], ids[mask]
		# sum up
		embed_sum = torch.zeros_like(self.ema_embed_sum)
		index, src = ids[:, None].expand(-1, x.size(-1)), x
		embed_sum.scatter_add_(0, index, src.to(embed_sum.dtype))
		cluster_size = torch.zeros_like(self.ema_cluster_size)
		index, src = ids, torch.ones_like(ids)
		cluster_size.scatter_add_(0, ids, src.to(cluster_size.dtype))
		if dist.is_available() and dist.is_initialized():
			dist.all_reduce(embed_sum)
			dist.all_reduce(cluster_size)
		# ema update
		d = self.ema_decay
		self.ema_cluster_size.mul_(d).add_(cluster_size, alpha=1 - d)
		self.ema_embed_sum.mul_(d).add_(embed_sum, alpha=1 - d)
		# laplace smoothing
		n = self.ema_cluster_size.sum()
		smoothed = (self.ema_cluster_size + self.ema_eps) * n \
			/ (n + self.vocab_size * self.ema_eps)
		smoothed.clamp_min_(self.ema_eps)
		self.embed.copy_(self.ema_embed_sum / smoothed[:, None])



class StackedCodebookQuantizer(nn.Module):
	def __init__(
		self, num_chunks, vocab_size, embed_dim, normalized=True,
		use_ema=False, ema_decay=0.99, ema_eps=1e-5
	):
		super().__init__()
		self.nc, self.v = num_chunks, vocab_size
		self.dc = embed_dim // self.nc
		self.quantizers = nn.ModuleList([CodebookQuantizer(
			vocab_size=vocab_size, dim=self.dc, normalized=normalized,
			use_ema=use_ema, ema_decay=ema_decay, ema_eps=ema_eps
		) for _ in range(self.nc)])
		self.use_ema = use_ema

	def forward(self, x):
		# each embedding is chunked at the last dimension
		x = x.unflatten(-1, (self.nc, -1))
		_out_, _logits_ = [], []
		for i, quantizer in enumerate(self.quantizers):
			# each chunk is processed independently
			out, logits = quantizer(x[..., i, :].clone())
			_out_.append(out); _logits_.append(logits)
		out = torch.cat(_out_, dim=-1)
		logits = torch.stack(_logits_, dim=-2)
		return out, logits

	def lookup(self, ids):
		_out_ = []
		for i, quantizer in enumerate(self.quantizers):
			# multiple indices at the last dimemsion
			_out_.append(quantizer.lookup(ids[..., i].clone()))
		return torch.cat(_out_, dim=-1)
	
	def ema_update(self, x, ids):
		x = x.unflatten(-1, (self.nc, -1))
		for i, quantizer in enumerate(self.quantizers):
			quantizer.ema_update(x[..., i, :], ids[..., i])



class ImageTokenizer(nn.Module):
	def __init__(self, config: ImageTokenizerConfig):
		super().__init__()
		self.config = config
		# load pretrained flextok
		dir = config.pretrained_flextok_dir
		self.flextok = FlexTokFromHub.from_pretrained(dir)
		self.custom_modules = []
		
		# flextok modules
		self.vae = self.flextok.vae
		self.encoder = self.flextok.encoder
		self.decoder = self.flextok.decoder
		self.regularizer = self.flextok.regularizer
		self.flow_matching = self.flextok.flow_matching_noise_module
		self.pipeline = self.flextok.pipeline

		# io keys pulled from flextok
		self.image_read_key = self.vae.images_read_key
		self.latents_write_key = self.vae.vae_latents_write_key
		self.latents_read_key = self.vae.vae_latents_read_key
		self.reconst_image_key = self.vae.images_reconst_write_key
		self.kl_key = self.vae.vae_kl_loss_write_key

		self.encoder_out_key = self.regularizer.latents_read_key
		self.quants_key = self.regularizer.quants_write_key
		self.tokens_key = self.regularizer.tokens_write_key
		
		self.register_sizes_key = self.encoder.module_dict['enc_register_module'].register_sizes_read_write_key
		self.eval_keep_k_key = self.decoder.module_dict['dec_nested_dropout'].eval_keep_k_read_key
		self.noise_key = self.flow_matching.noise_write_key
		self.noised_key = self.flow_matching.noised_images_write_key
		self.t_key = self.flow_matching.timesteps_write_key
		self.sigma_key = self.flow_matching.sigmas_write_key
		
		self.decoder_reconst_key = self.pipeline.reconst_write_key
		self.pipeline_latents_key = self.pipeline.latents_read_key or self.quants_key

		# relavent dims and shapes from flextok modules
		self.vae_downsample_factor = self.vae.downsample_factor
		self.latent_patch_size = self.encoder.module_dict['enc_patch_emb'].patch_sizes[0]
		self.image_patch_size = self.latent_patch_size * self.vae_downsample_factor
		self.max_tokens = self.encoder.module_dict['enc_register_module'].n_max
		max_patch_h, max_patch_w = self.encoder.module_dict['enc_posemb_module'].max_sizes
		self.img_max_height = max_patch_h * self.image_patch_size
		self.img_max_width = max_patch_w * self.image_patch_size
		
		# bridge encoder_dim -> token_dim -> decoder_dim
		d = config.quant_dim
		enc_to_latents = self.encoder.module_dict['enc_to_latents']
		new_enc_to_latents = LinearHead(
			read_key=enc_to_latents.read_key,
			write_key=enc_to_latents.write_key,
			dim=enc_to_latents.dim_in, dim_out=d,
			use_mup_readout=False, norm_layer=None,
			proj_bias=True
		)
		self.encoder.module_dict['enc_to_latents'] = new_enc_to_latents
		self.custom_modules.append(new_enc_to_latents)

		dec_from_latents = self.decoder.module_dict['dec_from_latents']
		new_dec_from_latents = LinearLayer(
			read_key=dec_from_latents.read_key,
			write_key=dec_from_latents.write_key,
			dim_in=d, dim=dec_from_latents.dim_out,
			proj_bias=True
		)
		self.decoder.module_dict['dec_from_latents'] = new_dec_from_latents
		self.custom_modules.append(new_dec_from_latents)

		pre_projs = []
		pre_projs.append(Projector(d, d, [d], nn.GELU))
		if config.quant_per_slot_proj:
			pre_projs.append(PerSlotLinear(self.max_tokens, d, d))
		self.pre_proj = nn.Sequential(*pre_projs)
		self.custom_modules.append(self.pre_proj)

		post_projs = []
		if config.quant_per_slot_proj:
			post_projs.append(PerSlotLinear(self.max_tokens, d, d))
		post_projs.append(Projector(d, d, [d], nn.GELU))
		self.post_proj = nn.Sequential(*post_projs)
		self.custom_modules.append(self.post_proj)
		
		# replace FSQ regularizer with stacked codebook quantizer
		self.quantizer = StackedCodebookQuantizer(
			num_chunks=config.codebook_num_chunks,
			vocab_size=config.codebook_vocab_size,
			embed_dim=config.quant_dim,
			normalized=config.codebook_normalized,
			use_ema=config.codebook_use_ema,
			ema_decay=config.codebook_ema_decay
		)
		self.custom_modules.append(self.quantizer)
	
	def get_num_tokens(self, h, w):
		# compute the default number of tokens, based on image resolution
		# example:
		# 	suppose the image tokenizer supports max res of (256, 256),
		# 	and the max tokens are 256, then an image of (128, 128) corresponds
		# 	to 64 tokens because it has a quarter of the area w.r.t. max area
		max_area = self.img_max_height * self.img_max_width
		num_tokens = int(h * w / max_area * self.max_tokens)
		return clamp(num_tokens, 1, self.max_tokens)
	
	def encode_tokens(self, images, num_tokens=None):
		# inference entry: batched tensor images in [-1, 1]
		data = {self.image_read_key: batch_to_list(images)}
		self.vae.sample_posterior = False
		data = self.vae.encode(data)

		n_tok = num_tokens or self.get_num_tokens(*images.size()[-2:])
		data[self.register_sizes_key] = [n_tok] * len(images)
		data = self.encoder(data)
		embs = list_to_batch(data[self.encoder_out_key])
		
		embs = self.pre_proj(embs)
		embs, logits = self.quantizer(embs)
		return logits.argmax(dim=-1)
	
	def decode_tokens(self, tokens, h, w, num_steps, keep_k=None):
		quants = self.quantizer.lookup(tokens)
		quants = self.post_proj(quants)
		data = {self.pipeline_latents_key: batch_to_list(quants)}
		keep_k = keep_k or quants.size(1)
		data[self.eval_keep_k_key] = [keep_k] * len(quants)
		h0 = math.ceil(h / self.vae_downsample_factor)
		w0 = math.ceil(w / self.vae_downsample_factor)
		data = self.pipeline(
			data_dict=data, timesteps=num_steps, verbose=False,
			vae_image_sizes=[(h0, w0)] * len(quants),
			guidance_scale=7.5, perform_norm_guidance=True,
		)
		data = self.vae.decode(data)
		images = list_to_batch(data[self.reconst_image_key])
		return images
