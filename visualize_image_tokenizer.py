import os
from tqdm.auto import tqdm
from torchvision.utils import make_grid
import torch
from accelerate.utils import set_seed

from models.image_tokenizer import ImageTokenizer
from utils.data import (
	UnifiedDataset,
	build_dataloader
)
from utils.config import ImageTokenizerConfig
from utils.tensor_ops import (
	pad_to_be_divisible_by,
	img_01_to_m1p1, img_m1p1_to_01,
	pil_to_tensor_01
)
from utils.train_and_eval import preliminary_configure
from utils.save_and_load import load_pt, save_image, set_state_dict


MODEL_PATH = './output/tokenizer.pt'
DATA_DIR = './data/ImageNet/val'
SAVE_DIR = './output/visualize_image_tokenizer'
IMG_SIZE = 256
NUM_DENOISE_STEPS = 35
KEEP_K_CHOICES = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256]
MAX_IMAGES = 500
BATCH_SIZE = 1
NUM_WORKERS = 1
SEED = 20021021

MODEL_CFG = ImageTokenizerConfig()


def resolve_model_path(path):
	if os.path.isdir(path):
		return f'{path}/model.pt'
	return path


def get_autocast_dtype():
	if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
		return torch.bfloat16
	return torch.float16


def main():
	preliminary_configure()
	if not torch.cuda.is_available():
		raise RuntimeError('single-GPU CUDA inference is required')

	model_path = resolve_model_path(MODEL_PATH)
	if not os.path.exists(model_path):
		raise FileNotFoundError(model_path)

	device = torch.device('cuda:0')
	set_seed(SEED)
	model = ImageTokenizer(MODEL_CFG).to(device)
	set_state_dict(model, load_pt(model_path))
	model.eval()

	if KEEP_K_CHOICES[-1] > model.max_tokens:
		raise ValueError(f'keep_k {KEEP_K_CHOICES[-1]} exceeds model.max_tokens {model.max_tokens}')

	dataset = UnifiedDataset(
		src_names=['val'], src_dirs=[DATA_DIR],
		task_src_names=['val'], infinite=False, shuffle=False
	)
	dataloader = build_dataloader(
		dataset, batch_size=BATCH_SIZE,
		num_workers=NUM_WORKERS, drop_last=False
	)

	with torch.inference_mode():
		for i, batch in enumerate(
			tqdm(dataloader, total=MAX_IMAGES, leave=False),
			start=1
		):
			if i > MAX_IMAGES:
				break

			x = torch.stack([pil_to_tensor_01(
				img, device=device, resize=IMG_SIZE,
				crop_ratio=1.0, crop_centered=True, random_hflip=False
			) for img in batch['jpg']], dim=0)
			x = pad_to_be_divisible_by(x, model.image_patch_size)

			with torch.autocast(device_type='cuda', dtype=get_autocast_dtype()):
				tokens = model.encode_tokens(
					img_01_to_m1p1(x),
					num_tokens=KEEP_K_CHOICES[-1]
				)
				cells = []
				for keep_k in KEEP_K_CHOICES:
					x_rec = model.decode_tokens(
						tokens=tokens,
						h=x.size(-2), w=x.size(-1),
						num_steps=NUM_DENOISE_STEPS,
						keep_k=keep_k
					)
					cells.append(img_m1p1_to_01(x_rec[0]).cpu())

			cells.append(x[0].cpu())
			grid = make_grid(torch.stack(cells, dim=0), nrow=4, padding=12)
			save_image(f'{SAVE_DIR}/{i}.jpg', grid)


if __name__ == '__main__':
	main()
