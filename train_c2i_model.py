from tqdm.auto import tqdm
from itertools import islice
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

from trainers.c2i_model import ClassToImageModelTrainer
from utils.data import (
	UnifiedDataset,
	build_dataloader,
)
from utils.config import (
	update_config_from_cli,
	ImageTokenizerConfig,
	Class2ImageModelConfig,
	Class2ImageModelOptimConfig,
	Class2ImageModelTrainConfig
)
from utils.train_and_eval import (
	preliminary_configure,
	AutoTimer,
	StagedScheduler,
)
from utils.save_and_load import save_dict, set_state_dict, load_pt



def main():
	preliminary_configure()
	model_cfg = Class2ImageModelConfig()
	tokenizer_cfg = ImageTokenizerConfig()
	optim_cfg = Class2ImageModelOptimConfig()
	train_cfg = Class2ImageModelTrainConfig()
	update_config_from_cli(model_cfg, 'model_config_file')
	update_config_from_cli(tokenizer_cfg, 'tokenizer_config_file')
	update_config_from_cli(optim_cfg, 'optim_config_file')
	update_config_from_cli(train_cfg, 'train_config_file')
	
	acc = Accelerator(gradient_accumulation_steps=train_cfg.grad_accum_steps)
	if acc.distributed_type == 'FSDP':
		acc.state.fsdp_plugin.use_orig_params = True
	if acc.is_main_process:
		print(model_cfg, optim_cfg, train_cfg, sep='\n\n')
	set_seed(train_cfg.seed, device_specific=True)
	local_step, step, logs = 0, 0, []
	
	lr_scheduler = StagedScheduler(default_value=1.0)
	for s in [s.strip() for s in train_cfg.lr_stages if s.strip()]:
		lr_scheduler.register_stage(*s.strip().split('_'))
	
	trainer = ClassToImageModelTrainer(model_cfg, tokenizer_cfg, optim_cfg)
	if train_cfg.pretrained_path:
		trainer.load_pretrained(train_cfg.pretrained_path)
	if train_cfg.resume_from_ckpt_dir:
		step = trainer.load_ckpt(train_cfg.resume_from_ckpt_dir)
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


		trainer.train_step(
			acc=acc, batch=batch,
			img_size=train_cfg.img_size,
			seq_len=train_cfg.seq_len,
			drop_cond_prob=train_cfg.drop_cond_prob,
			lr_scale=lr_scheduler(step),
			log=log
		)
		
		dir, is_last = '', local_step == train_cfg.steps_for_this_run
		if is_last and train_cfg.save_last_ckpt_dir:
			dir = train_cfg.save_last_ckpt_dir
		elif is_last or step % train_cfg.autosave_ckpt_every_n_steps == 0:
			name = train_cfg.autosave_ckpt_name_template.format(step=step)
			dir = f'{train_cfg.autosave_ckpt_root_dir}/{name}'
		if dir:
			trainer.unwrap_save_ckpt(dir, acc, step=step)
			
		if acc.is_main_process:
			if log is not None: logs.append(log)
			if step % train_cfg.flush_log_every_n_steps == 0:
				save_dict(train_cfg.save_log_path, *logs, mode='a'); logs = []
		timer()



if __name__ == '__main__':
	main()
