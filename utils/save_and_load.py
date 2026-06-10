import os
import json
import torch
from torchvision.utils import save_image as torch_save_image
import torch.distributed.checkpoint.state_dict as sd



def mkdir_of_path(path):
	os.makedirs(os.path.dirname(path), exist_ok=True)


def path_exist(path):
	return os.path.exists(path)


def load_dict(path):
	if not path_exist(path):
		return None
	with open(path, 'r', encoding='utf-8') as f:
		content = [json.loads(l) for l in f if l.strip()]
		if len(content) == 0:
			return {}
		elif len(content) == 1:
			return content[0]
		else:
			return content


def save_dict(path, *content, mode='a'):
	mkdir_of_path(path)
	with open(path, mode=mode, encoding='utf-8') as f:
		for item in content:
			f.write(json.dumps(item) + '\n')


def load_pt(path):
	if not path_exist(path):
		return None
	return torch.load(path, map_location='cpu', weights_only=False)



def get_state_dict(model, optim=None):
	opts = sd.StateDictOptions(full_state_dict=True, cpu_offload=True)
	if optim:
		return sd.get_state_dict(model, optim, options=opts)
	else:
		return sd.get_model_state_dict(model, options=opts)


def set_state_dict(
	model, model_sd,
	optim=None,optim_sd=None, strict=True
):
	opts = sd.StateDictOptions(full_state_dict=True, strict=strict)
	if optim and optim_sd:
		sd.set_state_dict(
			model=model, optimizers=optim, options=opts,
			model_state_dict=model_sd, optim_state_dict=optim_sd
		)
	else:
		sd.set_model_state_dict(model, model_sd, options=opts)


def save_pt(path, content):
	mkdir_of_path(path)
	torch.save(content, path)


def save_image(path, image):
	mkdir_of_path(path)
	torch_save_image(image, path)