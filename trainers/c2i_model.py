import torch
import torch.nn.functional as F
from torch.optim import AdamW
from accelerate import Accelerator

from utils import clamp
from utils.config import (
	Class2ImageModelConfig,
	Class2ImageModelOptimConfig,
	ImageTokenizerConfig
)
from models.c2i_model import Class2ImageModel
from utils.train_and_eval import (
	count_params,
	set_require_grad,
	scaled_lr,
	AutoTimer,
	maybe_log_metric
)
from utils.tensor_ops import (
	pil_to_tensor_01,
	pad_to_be_divisible_by,
	img_01_to_m1p1
)
from utils.save_and_load import (
	load_pt, save_pt,
	load_dict, save_dict,
	get_state_dict, set_state_dict
)



class ClassToImageModelTrainer():
	def __init__(
		self, model_cfg: Class2ImageModelConfig,
		tokenizer_cfg: ImageTokenizerConfig,
		optim_cfg: Class2ImageModelOptimConfig
	):
		self.optim_cfg = optim_cfg
		self.model = Class2ImageModel(
			config=model_cfg, tokenizer_config=tokenizer_cfg
		)
		self.model.tokenizer.decoder = None
		set_require_grad(True, self.model)
		set_require_grad(False, self.model.tokenizer)
		self.model.tokenizer.eval()
		self.optim = AdamW(
			[p for p in self.model.parameters() if p.requires_grad],
			lr=optim_cfg.lr_per_sample, betas=optim_cfg.optim_betas,
			weight_decay=optim_cfg.optim_weighft_decay
		)
	
	def prepare_all(self, acc, summarize=True):
		if summarize and acc.is_main_process:
			print('parameters count:')
			total_c = count_params(self.model)[0]
			llm_c = count_params(self.model.llm)[0]
			print(f'  llm: {llm_c}')
			tok_c = count_params(self.model.tokenizer)[0]
			print(f'  image tokenizer: {tok_c}')
			others_c = total_c - llm_c - tok_c
			print(f'  others: {others_c}')
		self.model, self.optim = acc.prepare(self.model, self.optim)
	
	def load_pretrained(self, path):
		set_state_dict(self.model, load_pt(path))

	def load_ckpt(self, dir):
		model_sd = load_pt(f'{dir}/model.pt')
		optim_sd = load_pt(f'{dir}/optim.pt')
		set_state_dict(self.model, model_sd, self.optim, optim_sd)
		return load_dict(f'{dir}/meta.json')['step']
	
	def unwrap_save_ckpt(self, dir, acc, step):
		model_sd, optim_sd = get_state_dict(self.model, self.optim)
		if acc.is_main_process:
			save_pt(f'{dir}/model.pt', model_sd)
			save_pt(f'{dir}/optim.pt', optim_sd)
			save_dict(f'{dir}/meta.json', {'step': step}, mode='w')
		acc.wait_for_everyone()
	
	def train_step(
		self, acc: Accelerator, batch, img_size, seq_len,
		drop_cond_prob, lr_scale=1.0, log=None
	):
		timer = AutoTimer()
		with torch.no_grad():
			model = acc.unwrap_model(self.model)
			cls = torch.tensor(batch['cls']).to(acc.device)
			img = torch.stack([pil_to_tensor_01(
				img, device=acc.device, resize=img_size,
				crop_ratio=1.0, crop_centered=True, random_hflip=False
			) for img in batch['jpg']], dim=0)

			p = model.tokenizer.image_patch_size
			img = img_01_to_m1p1(pad_to_be_divisible_by(img, p))
			seq_len = clamp(seq_len, 1, model.config.max_seq_len)
			tokens = model.tokenizer.encode_tokens(img, num_tokens=seq_len)

		with acc.accumulate(self.model):
			with acc.autocast():
				cond_drop=torch.rand(cls.size(0)).to(acc.device) < drop_cond_prob
				logits = self.model(cls, tokens, cond_drop)[:, 1:-1]
				loss = F.cross_entropy(logits.flatten(0, -2), tokens.flatten())

			acc.backward(loss)
			if acc.sync_gradients:
				params = [p for p in self.model.parameters() if p.requires_grad]
				norm = acc.clip_grad_norm_(params, self.optim_cfg.grad_clip_norm)
				if log is not None: log['grad_norm'] = norm.item()
				global_bs = acc.num_processes * tokens.size(0) \
					* acc.gradient_accumulation_steps
				with scaled_lr(self.optim, scale=lr_scale * global_bs):
					self.optim.step()
					self.optim.zero_grad()
		
		if log is not None:
			maybe_log_metric(log, 'loss', loss)
		acc.wait_for_everyone()
		
