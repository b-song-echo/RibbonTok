from tqdm.auto import tqdm
import warnings
from torchvision.utils import make_grid
import torch
import torch.nn as nn
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import set_seed
from torchmetrics.image import (
	FrechetInceptionDistance as FID,
	StructuralSimilarityIndexMeasure as SSIM,
	PeakSignalNoiseRatio as PSNR
)
from models.image_tokenizer import ImageTokenizer
from utils.data import (
	UnifiedDataset,
	build_dataloader
)
from utils.config import (
	update_config_from_cli,
	ImageTokenizerConfig,
	ImageTokenizerEvalConfig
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



class CodebookPerplexity(nn.Module):
	def __init__(self, num_chunks, vocab_size):
		super().__init__()
		self.nc, self.v = num_chunks, vocab_size
		self.count = nn.Buffer(torch.zeros(self.nc, self.v).long())
	
	def update(self, ids):
		ids = ids.detach().flatten(0, -2)
		for i in range(ids.size(-1)):
			self.count[i] += ids[:, i].bincount(minlength=self.v)
	
	def compute(self):
		count = self.count
		if dist.is_available() and dist.is_initialized():
			ws = dist.get_world_size()
			gather_list = [torch.zeros_like(count) for _ in range(ws)]
			dist.all_gather(gather_list, count)
			count = torch.stack(gather_list, dim=0).sum(dim=0)
		total = count.sum(dim=-1, keepdim=True).expand_as(count)
		mask = total > 0
		prob = torch.zeros_like(count).float()
		prob[mask] = count[mask] / total[mask]
		log_prob = (prob + 1e-8).log()
		return (-prob * log_prob).sum(dim=-1).exp() / self.v



def main():
	model_cfg = ImageTokenizerConfig()
	eval_cfg = ImageTokenizerEvalConfig()
	update_config_from_cli(model_cfg, 'model_config_file')
	update_config_from_cli(eval_cfg, 'eval_config_file')
	preliminary_configure()
	acc = Accelerator()

	set_seed(eval_cfg.seed)
	model = ImageTokenizer(model_cfg)
	set_state_dict(model, load_pt(eval_cfg.model_path))
	
	fid = FID(normalize=True).to(acc.device).set_dtype(torch.float64)
	ssim = SSIM(data_range=1.0).to(acc.device)
	psnr = PSNR(data_range=1.0).to(acc.device)
	perp = CodebookPerplexity(
		num_chunks=model.config.codebook_num_chunks,
		vocab_size=model.config.codebook_vocab_size
	).to(acc.device)
	
	model = acc.prepare(model)
	model.eval()
	num_samples = 0
	if acc.is_main_process:
		all_x, all_x_rec = [], []
	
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
			x = torch.stack([pil_to_tensor_01(
				img, device=acc.device, resize=eval_cfg.img_size,
				crop_ratio=1.0, crop_centered=True, random_hflip=False
			) for img in batch['jpg']], dim=0)
			x = pad_to_be_divisible_by(x, model.image_patch_size)

			with acc.autocast():
				x_ = img_01_to_m1p1(x)
				tokens = model.encode_tokens(x_)
				keep_k_1 = int(tokens.size(1) * eval_cfg.keep_tokens_ratio)
				keep_k_2 = eval_cfg.keep_k_tokens
				x_rec = model.decode_tokens(
					tokens=tokens, h=x.size(-2), w=x.size(-1),
					num_steps=eval_cfg.num_denoise_steps,
					keep_k=clamp(min(keep_k_1, keep_k_2), lower=1)
				)
				x_rec = img_m1p1_to_01(x_rec)

			fid.update(x, real=True)
			fid.update(x_rec, real=False)
			ssim.update(x_rec, x)
			psnr.update(x_rec, x)
			perp.update(tokens)

			x, x_rec = acc.gather(x), acc.gather(x_rec)
			if acc.is_main_process:
				all_x.append(x.cpu()); all_x_rec.append(x_rec.cpu())
			num_samples += x.size(0)
			if num_samples >= eval_cfg.max_num_samples:
				break

		metrics = {}
		metrics['fid'] = fid.compute().item()
		metrics['ssim'] = ssim.compute().item()
		metrics['psnr'] = psnr.compute().item()
		metrics['perp'] = [p.item() for p in perp.compute()]
	
	if acc.is_main_process:
		save_dict(eval_cfg.save_metrics_path, metrics, mode='w')
		n_cols = eval_cfg.save_grid_num_cols
		n_rows = eval_cfg.save_grid_num_rows
		n_grids = eval_cfg.save_num_grids
		n_cells_per_grid = n_cols * n_rows
		n_cells = n_grids * 	n_cells_per_grid
		all_x = torch.cat(all_x, dim=0)
		all_x_rec = torch.cat(all_x_rec, dim=0)
		all_cells = torch.cat([all_x, all_x_rec], dim=-1)
		all_cells = all_cells[torch.randperm(all_cells.size(0))[:n_cells]]

		for i in range(n_grids):
			start = i * n_cells_per_grid
			cells = all_cells[start:(start + n_cells_per_grid)]
			grid = make_grid(cells, nrow=n_rows, padding=12)
			path = f'{eval_cfg.save_grids_dir}/{(i + 1):03d}.jpg'
			save_image(path=path, image=grid)



if __name__ == '__main__':
	main()
