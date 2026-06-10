import math
import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as T
from einops import rearrange



def split_heads(x, nh) -> torch.Tensor:
	return rearrange(x, 'b l (nh dh) -> b nh l dh', nh=nh)


def merge_heads(x) -> torch.Tensor:
	return rearrange(x, 'b nh l dh -> b l (nh dh)')


def batch_to_list(x):
	return x.split(1, dim=0)


def list_to_batch(x):
	return torch.cat(x, dim=0)


def img_01_to_m1p1(x, clamp=True) -> torch.Tensor:
	x = x.clamp(0, 1) if clamp else x
	return x * 2 - 1


def img_m1p1_to_01(x, clamp=True) -> torch.Tensor:
	x = x.clamp(-1, 1) if clamp else x
	return x / 2 + 0.5


def batch_broadcast(tensor, reference):
	view = list(tensor.size()) + [1] * (reference.dim() - tensor.dim())
	return tensor.view(*view)


def patchify_2d(x, patch_size):
	pattern = '... c (h ph) (w pw) -> ... (h w) (ph pw c)'
	return rearrange(x, pattern, ph=patch_size, pw=patch_size)
	

def unpatchify_2d(x, grid_size, patch_size):
	(h, w), p = grid_size, patch_size
	pattern = '... (h w) (ph pw c) -> ... c (h ph) (w pw)'
	return rearrange(x, pattern, ph=p, pw=p, h=h, w=w)


def get_grid_size_2d(tensor, patch_size):
	h, w = tensor.size()[-2:]
	return math.ceil(h / patch_size), math.ceil(w / patch_size)


def pad_to_be_divisible_by(img, granularity, value=1.0):
	def get_pad_size(size, granularity):
		target_size = math.ceil(size / granularity) * granularity
		total_pad_size = target_size - size
		pad_size_0 = total_pad_size // 2
		pad_size_1 = total_pad_size - pad_size_0
		return pad_size_0, pad_size_1
	h, w = img.size()[-2:]
	pad_h = get_pad_size(h, granularity)
	pad_w = get_pad_size(w, granularity)
	return F.pad(img, pad_w + pad_h, mode='constant', value=value)


def fitted_center_crop_resize(x, *target_sizes, mode=None):
	b, c, *sizes = x.size()
	assert 1 <=len(target_sizes) <= 3
	assert len(sizes) == len(target_sizes)
	ratio = min([s_in / s_out for s_in, s_out in zip(sizes, target_sizes)])
	slices = [slice(0, b), slice(0, c)]
	for s_in, s_out in zip(sizes, target_sizes):
		s_in_new = min(int(round(s_out * ratio)), s_in)
		start = (s_in - s_in_new) // 2
		slices.append(slice(start, start + s_in_new))
	if len(target_sizes) == 1:
		default_mode = 'linear'
	elif len(target_sizes) == 2:
		default_mode = 'bilinear'
	elif len(target_sizes) == 3:
		default_mode = 'trilinear'
	mode = mode or default_mode
	return F.interpolate(x[*slices], target_sizes, mode=mode)


def pil_to_tensor_01(
	img, device, resize=None, crop_ratio=1.0,
	crop_centered=True, random_hflip=False
):
	img = T.to_image(img).to(device, non_blocking=True)
	if resize:
		img = T.resize(img, int(resize / crop_ratio))
	_, h, w = T.get_dimensions(img)
	if crop_centered:
		top = round((h - resize) / 2)
		left = round((w - resize) / 2)
	else:
		top = torch.randint(0, h - resize + 1, ()).item()
		left = torch.randint(0, w - resize + 1, ()).item()
	img = T.crop(img, top, left, resize, resize)
	if random_hflip and torch.rand(()).item() < 0.5:
		img = T.horizontal_flip(img)
	img = T.to_dtype(img, torch.float32, scale=True)
	return img