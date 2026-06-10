import torch
import torch.nn as nn
import time
import math
import warnings
from accelerate import Accelerator
from contextlib import contextmanager, nullcontext
from diffusers.utils import logging
import torch.distributed as dist



def count_params(module):
	total = sum(p.numel() for p in module.parameters())
	trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
	return total, trainable


def set_require_grad(state, *modules, substrs=None):
	for module in modules:
		for name, p in module.named_parameters():
			if (not substrs) or any(s in name for s in substrs):
				p.requires_grad_(state)


def preliminary_configure():
	warnings.filterwarnings('ignore')
	logging.set_verbosity_error()
	torch.backends.cudnn.allow_tf32 = True
	torch.backends.cudnn.benchmark = True
	torch.backends.cudnn.deterministic = False
	torch.multiprocessing.set_sharing_strategy('file_system')


def maybe_log_metric(log, key, tensor=None):
	if isinstance(tensor, torch.Tensor):
		tensor = tensor.detach()
		if dist.is_available() and dist.is_initialized():
			dist.all_reduce(tensor)
			tensor /= dist.get_world_size()
		log[key] = tensor.item()


class AutoTimer():
	def __init__(self):
		self.last_tick = time.time()
	
	def __call__(self):
		tick = time.time()
		duration = tick - self.last_tick
		self.last_tick = tick
		return duration



class StagedScheduler():
	def __init__(self, default_value=1.0):
		self.stages = []
		self.default_value = default_value
	
	def register_stage(self, mode, start, end, start_value, end_value):
		assert mode in ['linear', 'cosine']
		s, e = int(start), int(end)
		svalue, evalue = float(start_value), float(end_value)
		self.stages.append((mode, s, e, svalue, evalue))
	
	def __call__(self, step):
		for schedule, start, end, start_value, end_value in self.stages:
			if step not in range(start, end):
				continue
			if schedule == 'linear':
				t = (step - start) / (end - start)
				return start_value + (end_value - start_value) * t
			elif schedule == 'cosine':
				t = (step - start) / (end - start)
				t = (1 - math.cos(math.pi * t)) / 2
				return start_value + (end_value - start_value) * t
		return self.default_value



@contextmanager
def scaled_lr(optimizer: torch.optim.Optimizer, scale):
	lrs = [group['lr'] for group in optimizer.param_groups]
	try:
		for group in optimizer.param_groups:
			group['lr'] *= scale
		yield
	finally:
		for group, lr in zip(optimizer.param_groups, lrs):
			group['lr'] = lr



class EMA():
	def __init__(self, decay):
		self.state = {}
		self.decay = decay

	@torch.no_grad()
	def update(self, new_state):
		if not new_state:
			return
		for k, v in new_state.items():
			v = v.detach().cpu()
			if k not in self.state:
				self.state[k] = v
			else:
				self.state[k].mul_(self.decay).add_(v, alpha=1 - self.decay)
	
	def __call__(self):
		return self.state