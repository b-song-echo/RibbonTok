from tqdm.auto import tqdm
from itertools import islice
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed, broadcast

from trainers.image_tokenizer import ImageTokenizerTrainer
from utils.data import (
	UnifiedDataset,
	build_dataloader,
)
from utils.config import (
	update_config_from_cli,
	ImageTokenizerConfig,
	ImageTokenizerOptimConfig,
	ImageTokenizerTrainConfig,
)
from utils.train_and_eval import (
	preliminary_configure,
	AutoTimer,
	StagedScheduler,
	EMA
)
from utils.save_and_load import save_dict
from utils import clamp



def main():
	preliminary_configure()
	model_cfg = ImageTokenizerConfig()
	optim_cfg = ImageTokenizerOptimConfig()
	train_cfg = ImageTokenizerTrainConfig()
	update_config_from_cli(model_cfg, 'model_config_file')
	update_config_from_cli(optim_cfg, 'optim_config_file')
	update_config_from_cli(train_cfg, 'train_config_file')
	
	acc = Accelerator(gradient_accumulation_steps=train_cfg.grad_accum_steps)	
	if acc.is_main_process:
		print(model_cfg, optim_cfg, train_cfg, sep='\n\n')
	set_seed(train_cfg.seed, device_specific=True)
	local_step, step, logs = 0, 0, []
	
	lr_scheduler = StagedScheduler(default_value=1.0)
	for s in [s.strip() for s in train_cfg.lr_stages if s.strip()]:
		lr_scheduler.register_stage(*s.strip().split('_'))
	vq_temp_scheduler = StagedScheduler(default_value=0.01)
	for s in [s for s in train_cfg.vq_temp_stages if s.strip()]:
		vq_temp_scheduler.register_stage(*s.strip().split('_'))
	
	ema_window = train_cfg.ema_over_last_n_steps
	ema_frequency = train_cfg.ema_update_every_n_steps
	model_ema = EMA(
		decay=(1 - ema_frequency / ema_window),
	) if ema_window > 1 else None # disabled when window is 1
	
	trainer = ImageTokenizerTrainer(model_cfg, optim_cfg)
	if train_cfg.pretrained_path:
		trainer.load_pretrained(path=train_cfg.pretrained_path)
	if train_cfg.resume_from_ckpt_dir:
		dir = train_cfg.resume_from_ckpt_dir
		step = trainer.load_ckpt(dir=dir, model_ema=model_ema)
	trainer.prepare_all(acc, summarize=True)

	dataset = UnifiedDataset(
		src_names=['train'], src_dirs=[train_cfg.data_dir],
		task_src_names=['train'], infinite=True, shuffle=True
	)
	dataloader = build_dataloader(
		dataset, batch_size=train_cfg.batch_size_per_process,
		num_workers=train_cfg.num_workers_per_process, drop_last=True
	)
	
	timer = AutoTimer()
	for batch in tqdm(
		islice(dataloader, train_cfg.steps_for_this_run),
		initial=1, total=train_cfg.steps_for_this_run,
		leave=False, disable=not acc.is_main_process
	):
		local_step += 1; step += 1; bs = len(batch['jpg'])
		log = {} if step % train_cfg.log_metrics_every_n_steps == 0 else None
		if log is not None: log['step'] = step

		downsample_scale = broadcast(torch.empty(()).uniform_(
			train_cfg.min_downsample_scale, train_cfg.max_downsample_scale
		).to(acc.device)).item()
		start_step = train_cfg.drop_tokens_start_at_step
		prob = 0 if step < start_step else train_cfg.drop_tokens_prob
		drop = torch.rand(bs) < prob
		ratio = torch.empty(bs).uniform_(0, train_cfg.max_drop_tokens_ratio)
		drop_tokens_ratio = torch.where(drop, ratio, 0).to(acc.device)
		ste_dropout = torch.rand(bs).to(acc.device) < train_cfg.ste_dropout

		trainer.train_step(
			acc=acc, batch=batch,
			img_size=train_cfg.img_size,
			data_aug=train_cfg.data_aug,
			latents_sample=train_cfg.latents_sample,
			downsample_scale=downsample_scale,
			drop_tokens_ratio=drop_tokens_ratio,
			ste_dropout=ste_dropout,
			force_same_ids_across_res=train_cfg.force_same_ids_across_res,
			vq_temp=vq_temp_scheduler(step),
			lr_scale=lr_scheduler(step),
			log=log
		)
		
		if model_ema and step % ema_frequency == 0:
			trainer.unwrap_update_ema(acc, model_ema=model_ema)
		
		dir, is_last = '', local_step == train_cfg.steps_for_this_run
		if is_last and train_cfg.save_last_ckpt_dir:
			dir = train_cfg.save_last_ckpt_dir
		elif is_last or step % train_cfg.autosave_ckpt_every_n_steps == 0:
			name = train_cfg.autosave_ckpt_name_template.format(step=step)
			dir = f'{train_cfg.autosave_ckpt_root_dir}/{name}'
		if dir:
			trainer.unwrap_save_ckpt(dir, acc, step=step, model_ema=model_ema)
			
		if acc.is_main_process:
			if log is not None: logs.append(log)
			if step % train_cfg.flush_log_every_n_steps == 0:
				save_dict(train_cfg.save_log_path, *logs, mode='a'); logs = []
		timer()



if __name__ == '__main__':
	main()