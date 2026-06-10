from dataclasses import dataclass, field
from argparse import ArgumentParser
import yaml



@dataclass
class ImageTokenizerConfig:
	img_channels: int = 3
	pretrained_flextok_dir: str = './model/FlexTok-d18-d28-IN1k'
	quant_dim: int = 256
	quant_per_slot_proj: bool = True
	codebook_num_chunks: int = 4
	codebook_vocab_size: int = 4096
	codebook_normalized: bool = True
	codebook_use_ema: bool = False
	codebook_ema_decay: float = 0.995


@dataclass
class ImageTokenizerOptimConfig:
	unfreeze_vae: bool = False
	unfreeze_encoder: bool = False
	unfreeze_decoder: bool = False
	lr_per_sample: float = 1e-7
	vae_lr_scale: float = 1.0
	encoder_lr_scale: float = 1.0
	decoder_lr_scale: float = 1.0
	grad_clip_norm: float = 3.0
	optim_weight_decay: float = 1e-3
	optim_betas: tuple[float] = (0.9, 0.99)
	diff_loss_weight: float = 1.0
	vq_loss_weight: float = 1.0
	vq_codebook_loss_weight: float = 1.0
	vq_commit_loss_weight: float = 0.25
	vq_entropy_loss_weight: float = 0.1
	img0_loss_weight: float = 1.0
	img1_loss_weight: float = 1.0
	img2_loss_weight: float = 1.0


@dataclass
class ImageTokenizerTrainConfig:
	pretrained_path: str = ''  # kept as empty to skip
	resume_from_ckpt_dir: str = ''  # kept as empty to skip
	save_log_path: str = './output/log.jsonl'
	log_metrics_every_n_steps: int = 1
	flush_log_every_n_steps: int = 100
	autosave_ckpt_root_dir: str = './output'
	autosave_ckpt_name_template: str = '{step:08d}.ckpt'
	autosave_ckpt_every_n_steps: int = 1000
	save_last_ckpt_dir: str = ''  # kept as empty to follow aotosave
	data_dir: str = './data/ImageNet/train'
	img_size: int = 256
	data_aug: bool = False
	latents_sample: bool = False
	min_downsample_scale: float = 0.5
	max_downsample_scale: float = 0.5
	max_drop_tokens_ratio: float = 1.0
	drop_tokens_prob: float = 0.0
	drop_tokens_start_at_step: int = 1
	ste_dropout: float = 0.0
	force_same_ids_across_res: bool = True
	ema_over_last_n_steps: float = 1000
	ema_update_every_n_steps: int = 25
	grad_accum_steps: int = 10
	lr_stages: list[str] = field(default_factory=lambda: [''])
	vq_temp_stages: list[str] = field(default_factory=lambda: [''])
	steps_for_this_run: int = 50000
	batch_size_per_process: int = 64
	num_workers_per_process: int = 8
	seed: int = 20021021


@dataclass
class ImageTokenizerEvalConfig:
	model_path: str = ''
	data_dir: str = ''
	max_num_samples: int = 1280
	save_metrics_path: str = ''
	save_grids_dir: str = ''
	save_num_grids: int = 1
	save_grid_num_cols: int = 4
	save_grid_num_rows: int = 4
	img_size: int = 256
	keep_tokens_ratio: float = 1.0
	keep_k_tokens: int = 256
	num_denoise_steps: int = 50
	num_workers_per_process: int = 8
	batch_size_per_process: int = 64
	seed: int = 20021021


@dataclass
class Class2ImageModelConfig:
	pretrained_tokenizer_path: str = './output/tokenizer.pt'
	pretrained_llm_dir: str = './model/Llama'
	num_classes: int = 1000
	max_seq_len: int = 256


@dataclass
class Class2ImageModelOptimConfig:
	lr_per_sample: float = 1e-7
	grad_clip_norm: float = 3.0
	optim_weight_decay: float = 1e-3
	optim_betas: tuple[float] = (0.9, 0.99)


@dataclass
class Class2ImageModelTrainConfig:
	pretrained_path: str = ''  # kept as empty to skip
	resume_from_ckpt_dir: str = ''  # kept as empty to skip
	save_log_path: str = './output/log.jsonl'
	log_metrics_every_n_steps: int = 1
	flush_log_every_n_steps: int = 100
	autosave_ckpt_root_dir: str = './output'
	autosave_ckpt_name_template: str = '{step:08d}.ckpt'
	autosave_ckpt_every_n_steps: int = 1000
	save_last_ckpt_dir: str = ''  # kept as empty to follow aotosave
	data_dir: str = './data/ImageNet/train'
	img_size: int = 256
	seq_len: int = 64
	drop_cond_prob: float = 0.2
	grad_accum_steps: int = 10
	lr_stages: list[str] = field(default_factory=lambda: [''])
	steps_for_this_run: int = 50000
	batch_size_per_process: int = 64
	num_workers_per_process: int = 8
	seed: int = 20021021


@dataclass
class Class2ImageModelEvalConfig:
	model_path: str = ''
	data_dir: str = ''
	max_num_samples: int = 1280
	save_metrics_path: str = ''
	save_grids_dir: str = ''
	save_num_grids: int = 1
	save_grid_num_cols: int = 4
	save_grid_num_rows: int = 4
	img_size: int = 256
	max_tokens: int = 64
	num_denoise_steps: int = 50
	guidance_scale: float = 1.0
	temperature: float = 1.0
	top_k: int = 0
	top_p: float = 1.0
	num_workers_per_process: int = 8
	batch_size_per_process: int = 64
	seed: int = 20021021



def update_config_from_cli(config, file_name_arg):
	# level0: dataclass defaults
	# level1: yaml config file (overrides level1)
	# level2: CLI arguments (overrides level0 and level1)
	p = ArgumentParser()
	# add CLI arguments
	p.add_argument(f'--{file_name_arg}', type=str, default=None)
	for k, v in vars(config).items():
		if isinstance(v, bool):
			t = lambda s: s.strip().lower() in ['true', 'yes']
			p.add_argument(f'--{k}', type=t, default=None)
		elif isinstance(v, (int, float, str)):
			p.add_argument(f'--{k}', type=type(v), default=None)
		elif isinstance(v, (list, tuple)):
			assert len(v) > 0; nargs = '+' if isinstance(v, list) else len(v)
			p.add_argument(f'--{k}', nargs=nargs, type=type(v[0]), default=None)			
	# process CLI arguments
	args, _ = p.parse_known_args()
	
	# level1 overrides level0
	config_path = getattr(args, file_name_arg)
	if config_path:
		with open(config_path, 'r', encoding='utf-8') as f:
			yaml_config_dict = yaml.safe_load(f) or {}
		for k, update in yaml_config_dict.items():
			v = getattr(config, k)
			if isinstance(v, (bool, int, float, str)):
				if isinstance(v, str):
					update = str(update).strip()
				setattr(config, k, type(v)(update))
			elif isinstance(v, (list, tuple)):
				assert len(update) > 0
				setattr(config, k, type(v)([type(v[0])(i) for i in update]))
	
	# level2 overrides level0 and level1
	for k, v in vars(config).items():
		update = getattr(args, k)
		if update is not None:
			if isinstance(v, str):
				update = str(update).strip()
			setattr(config, k, type(v)(update))
