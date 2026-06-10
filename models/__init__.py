import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum

from utils.tensor_ops import fitted_center_crop_resize



class Projector(nn.Module):
	def __init__(
		self, in_dim, out_dim, hidden_dims=[],
		activation=nn.SiLU, hidden_norm=False
	):
		super().__init__()
		out_dim = hidden_dims + [out_dim]
		_in, _out = in_dim, out_dim.pop(0)
		layers = [nn.Linear(_in, _out)]
		while out_dim:
			_in, _out = _out, out_dim.pop(0)
			if hidden_norm:
				layers += [nn.LayerNorm(_in)]
			layers += [activation(), nn.Linear(_in, _out)]
		self.mlp = nn.Sequential(*layers)
	
	def forward(self, x):
		return self.mlp(x)



class PerSlotLinear(nn.Module):
	def __init__(self, max_slots, in_dim, out_dim):
		super().__init__()
		self.w = nn.Parameter(torch.empty(max_slots, in_dim, out_dim))
		self.b = nn.Parameter(torch.empty(max_slots, out_dim))
		bound = 1 / math.sqrt(out_dim)
		nn.init.uniform_(self.w, -bound, bound)
		nn.init.uniform_(self.b, -bound, bound)
	
	def forward(self, x):
		w, b = self.w[:x.size(-2)], self.b[:x.size(-2)]
		return einsum(x, w, '... l in, l in out -> ... l out') + b
	


class SinusoidalEmbed(nn.Module):
	def __init__(self, dim, period=10000):
		super().__init__()
		half = dim // 2
		freqs = (-math.log(period) * torch.arange(half) / half).exp()
		self.freqs = nn.Buffer(freqs)
	
	def forward(self, idx):
		embed = self.freqs * idx[..., None]
		return torch.cat([embed.sin(), embed.cos()], dim=-1)



class SinusoidalPosEmbed(nn.Module):
	def __init__(self, dim, centered, num_axis, period=10000):
		super().__init__()
		self.centered = centered
		self.sinusoidal = SinusoidalEmbed(128, period=period)
		self.proj = Projector(128 * num_axis, dim, [dim], nn.SiLU)
	
	def forward(self, x, *axial_lengths):
		_index_ = [torch.arange(l).to(x.device) for l in axial_lengths]
		_index_ = [t - (len(t) // 2 if self.centered else 0) for t in _index_]
		_index_ = torch.meshgrid(*_index_, indexing='ij')
		_embeds_ = [self.sinusoidal(t.reshape(-1)) for t in _index_]
		embeds = torch.cat(_embeds_, dim=-1)
		return x + self.proj(embeds).to(x.dtype)



class LearnedPosEmbed(nn.Module):
	def __init__(self, dim, centered, normalized, max_axial_lengths):
		super().__init__()
		self.centered, self.normalized = centered, normalized
		self.embeds = nn.Parameter(torch.empty(*max_axial_lengths, dim))
		nn.init.normal_(self.embeds, std=0.02)
	
	def forward(self, x, *axial_lengths):
		slices = []
		for i, length in enumerate(axial_lengths):
			max_length = self.embeds.size(i)
			l = max_length if self.normalized else length
			start = (max_length - l) // 2 if self.centered else 0
			slices.append(slice(start, start + l))
		embeds = self.embeds[*slices]
		
		if not self.normalized:
			embeds = rearrange(embeds, '... d -> 1 (...) d')
		else:
			embeds = rearrange(embeds, '... d -> 1 d ...')
			embeds = fitted_center_crop_resize(embeds, *axial_lengths)
			embeds = rearrange(embeds, '1 d ... -> 1 (...) d')
		return x + embeds.to(x.dtype)



class DropPath(nn.Module):
	def __init__(self, prob=0.0, batch_dim=0):
		super().__init__()
		self.prob, self.batch_dim = prob, batch_dim
	
	def forward(self, x):
		if self.prob == 0.0 or not self.training:
			return x
		shape = [1] * x.dim()
		shape[self.batch_dim] = x.size(self.batch_dim)
		keep = torch.rand(*shape).to(x.device) >= self.prob
		return x * keep.to(x.dtype) / (1 - self.prob)
