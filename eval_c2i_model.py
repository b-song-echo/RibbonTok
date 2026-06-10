from tqdm.auto import tqdm
import warnings
from torchvision.utils import make_grid
import torchvision.transforms.functional as T
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import set_seed, gather_object
from torchmetrics.image import (
	FrechetInceptionDistance as FID,
	InceptionScore as IS
)
from models.c2i_model import Class2ImageModel
from utils.data import (
	UnifiedDataset,
	build_dataloader
)
from utils.config import (
	update_config_from_cli,
	ImageTokenizerConfig,
	Class2ImageModelConfig,
	Class2ImageModelEvalConfig
)
from utils.tensor_ops import (
	pad_to_be_divisible_by,
	img_01_to_m1p1, img_m1p1_to_01,
	pil_to_tensor_01
)
from utils.train_and_eval import (
	preliminary_configure
)
from utils.save_and_load import (
	load_pt, save_dict,
	save_image,
	set_state_dict
)
from utils import clamp


def make_label_patch(label, h, w):
	patch = Image.new('RGB', (w, h), color=(255, 255, 255))
	draw = ImageDraw.Draw(patch)
	text = str(label)
	font = ImageFont.load_default()
	try:
		l, t, r, b = draw.textbbox((0, 0), text, font=font)
		tw, th = r - l, b - t
	except:
		tw, th = draw.textsize(text, font=font)
	x = (w - tw) // 2
	y = (h - th) // 2
	draw.text((x, y), text, fill=(0, 0, 0), font=font)
	return T.to_tensor(patch)



def main():
	model_cfg = Class2ImageModelConfig()
	tokenizer_cfg = ImageTokenizerConfig()
	eval_cfg = Class2ImageModelEvalConfig()
	update_config_from_cli(model_cfg, 'model_config_file')
	update_config_from_cli(tokenizer_cfg, 'tokenizer_config_file')
	update_config_from_cli(eval_cfg, 'eval_config_file')
	preliminary_configure()
	acc = Accelerator()

	set_seed(eval_cfg.seed)
	model = Class2ImageModel(model_cfg, tokenizer_cfg)
	set_state_dict(model, load_pt(eval_cfg.model_path), strict=False)
	
	_device = torch.device(f'cuda:{acc.local_process_index}')
	fid = FID(
		normalize=True, sync_on_compute=True
	).to(_device).set_dtype(torch.float64)
	icpt = IS(normalize=True, sync_on_compute=True).to(_device)
	
	model = acc.prepare(model)
	model.eval()
	num_samples = 0
	if acc.is_main_process:
		all_clses, all_imgs, all_gen_imgs = [], [], []
	
	dataset = UnifiedDataset(
		src_names=['val'], src_dirs=[eval_cfg.data_dir],
		task_src_names=['val'], infinite=False, shuffle=False
	)
	dataloader = build_dataloader(
		dataset, batch_size=eval_cfg.batch_size_per_process,
		num_workers=eval_cfg.num_workers_per_process, drop_last=True
	)
	
	with torch.inference_mode():
		model = acc.unwrap_model(model)
		for batch in tqdm(
			dataloader, initial=1, leave=False,
			disable=not acc.is_main_process
		):
			cls = torch.tensor(batch['cls']).to(acc.device)
			img = torch.stack([pil_to_tensor_01(
				img, device=acc.device, resize=eval_cfg.img_size,
				crop_ratio=1.0, crop_centered=True, random_hflip=False
			) for img in batch['jpg']], dim=0)

			with acc.autocast():
				gen_img = model.generate(
					cls=cls, max_tokens=eval_cfg.max_tokens,
					h=img.size(-2), w=img.size(-1),
					guidance_scale=eval_cfg.guidance_scale,
					temperature=eval_cfg.temperature,
					top_k=eval_cfg.top_k, top_p=eval_cfg.top_p,
					num_denoise_steps=eval_cfg.num_denoise_steps
				)
			
			fid.update(img, real=True)
			fid.update(gen_img, real=False)
			icpt.update(gen_img)

			cls, img = acc.gather(cls), acc.gather(img)
			gen_img = acc.gather(gen_img)
			if acc.is_main_process:
				all_clses.append(cls.cpu()); all_imgs.append(img.cpu())
				all_gen_imgs.append(gen_img.cpu())
			num_samples += cls.size(0)
			if num_samples >= eval_cfg.max_num_samples:
				break

		metrics = {}
		metrics['fid'] = fid.compute().item()
		metrics['icpt'] = [i.item() for i in icpt.compute()]
	
	if acc.is_main_process:
		save_dict(eval_cfg.save_metrics_path, metrics, mode='w')
		n_cols = eval_cfg.save_grid_num_cols
		n_rows = eval_cfg.save_grid_num_rows
		n_grids = eval_cfg.save_num_grids
		n_cells_per_grid = n_cols * n_rows
		n_cells = n_grids * n_cells_per_grid
		all_clses = torch.cat(all_clses, dim=0)
		all_imgs = torch.cat(all_imgs, dim=0)
		all_gen_imgs = torch.cat(all_gen_imgs, dim=0)
		
		all_cells = []
		rand_ids = torch.randperm(all_imgs.size(0))
		all_clses = all_clses[rand_ids][:n_cells]
		all_imgs = all_imgs[rand_ids][:n_cells]
		all_gen_imgs = all_gen_imgs[rand_ids][:n_cells]
		for cls, img, gen_img in zip(all_clses, all_imgs, all_gen_imgs):
			cls_img = make_label_patch(cls.item(), img.size(-2), img.size(-1))
			all_cells.append(torch.cat([cls_img, img, gen_img], dim=-1))
		all_cells = torch.stack(all_cells, dim=0)
		
		for i in range(n_grids):
			start = i * n_cells_per_grid
			cells = all_cells[start:(start + n_cells_per_grid)]
			grid = make_grid(cells, nrow=n_rows, padding=12)
			path = f'{eval_cfg.save_grids_dir}/{(i + 1):03d}.jpg'
			save_image(path=path, image=grid)



if __name__ == '__main__':
	main()
