import os
from tqdm.auto import tqdm
from torchvision.utils import make_grid
import torch
from accelerate.utils import set_seed

from models.c2i_model import Class2ImageModel
from utils.config import (
	ImageTokenizerConfig,
	Class2ImageModelConfig
)
from utils.tensor_ops import img_m1p1_to_01
from utils.train_and_eval import preliminary_configure
from utils.save_and_load import load_pt, save_image, set_state_dict


TOKENIZER_PATH = './output/tokenizer.pt'
C2I_MODEL_PATH = './output/c2i_model.pt'
SAVE_DIR = './output/visualize_c2i_model'
IMG_SIZE = 256
NUM_DENOISE_STEPS = 35
MAX_TOKENS = 256
KEEP_K_CHOICES = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256]
CFG_SCALES = [1.0, 3.0, 5.0]
CLASS_CHOICES = [0, 1, 2, 3, 4]
NUM_TRIES = 10
TOP_K = 0
TOP_P = 0.95
TEMPERATURE = 1.0
SEED = 20021021

TOKENIZER_CFG = ImageTokenizerConfig()
MODEL_CFG = Class2ImageModelConfig(
	pretrained_tokenizer_path=TOKENIZER_PATH,
	max_seq_len=MAX_TOKENS
)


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

	tokenizer_path = resolve_model_path(TOKENIZER_PATH)
	c2i_model_path = resolve_model_path(C2I_MODEL_PATH)
	for path in [tokenizer_path, c2i_model_path]:
		if not os.path.exists(path):
			raise FileNotFoundError(path)

	device = torch.device('cuda:0')
	set_seed(SEED)
	model_cfg = Class2ImageModelConfig(
		pretrained_tokenizer_path=tokenizer_path,
		pretrained_llm_dir=MODEL_CFG.pretrained_llm_dir,
		num_classes=MODEL_CFG.num_classes,
		max_seq_len=MODEL_CFG.max_seq_len
	)
	model = Class2ImageModel(model_cfg, TOKENIZER_CFG).to(device)
	set_state_dict(model, load_pt(c2i_model_path), strict=False)
	model.eval()

	if MAX_TOKENS > model.config.max_seq_len:
		raise ValueError(f'max_tokens {MAX_TOKENS} exceeds model.config.max_seq_len {model.config.max_seq_len}')
	if KEEP_K_CHOICES[-1] > MAX_TOKENS:
		raise ValueError(f'keep_k {KEEP_K_CHOICES[-1]} exceeds max_tokens {MAX_TOKENS}')

	with torch.inference_mode():
		for cls_idx in tqdm(CLASS_CHOICES, leave=False):
			cls = torch.tensor([cls_idx], device=device)
			for cfg in CFG_SCALES:
				cells = []
				for _ in tqdm(range(NUM_TRIES), leave=False):
					with torch.autocast(device_type='cuda', dtype=get_autocast_dtype()):
						tokens = model.generate_tokens(
							cls=cls,
							max_tokens=MAX_TOKENS,
							h=IMG_SIZE, w=IMG_SIZE,
							guidance_scale=cfg,
							temperature=TEMPERATURE,
							top_k=TOP_K,
							top_p=TOP_P,
							num_denoise_steps=NUM_DENOISE_STEPS
						)
						for keep_k in KEEP_K_CHOICES:
							img = model.tokenizer.decode_tokens(
								tokens=tokens,
								h=IMG_SIZE, w=IMG_SIZE,
								num_steps=NUM_DENOISE_STEPS,
								keep_k=keep_k
							)
							cells.append(img_m1p1_to_01(img[0]).cpu())

				grid = make_grid(
					torch.stack(cells, dim=0),
					nrow=len(KEEP_K_CHOICES),
					padding=8
				)
				save_image(f'{SAVE_DIR}/{cls_idx}_{cfg}.jpg', grid)


if __name__ == '__main__':
	main()
