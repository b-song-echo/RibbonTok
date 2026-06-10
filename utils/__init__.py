import math
import torch
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding, apply_rotary_emb



def clamp(value, lower=None, upper=None):
	if lower is not None:
		value = max(value, lower)
	if upper is not None:
		value = min(value, upper)
	return value
