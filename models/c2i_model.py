import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from models import LearnedPosEmbed, Projector
from models.image_tokenizer import ImageTokenizer
from utils.config import Class2ImageModelConfig, ImageTokenizerConfig
from utils.tensor_ops import img_m1p1_to_01
from utils import clamp
from utils.save_and_load import set_state_dict, load_pt



class Class2ImageModel(nn.Module):
	def __init__(
		self, config: Class2ImageModelConfig,
		tokenizer_config: ImageTokenizerConfig,
	):
		super().__init__()
		self.config = config
		self.tokenizer = ImageTokenizer(tokenizer_config)
		tokenizer_sd = load_pt(config.pretrained_tokenizer_path)
		set_state_dict(self.tokenizer, tokenizer_sd)
		
		dtype = torch.bfloat16
		self.llm = AutoModelForCausalLM.from_pretrained(
			config.pretrained_llm_dir, dtype=dtype
		)
		offset = 0
		self.img_token_offset = offset
		offset += self.tokenizer.config.codebook_vocab_size
		self.cls_token_offset = offset
		offset += self.config.num_classes
		self.null_token = offset; offset += 1
		self.bos_token = offset; offset += 1
		self.pad_token = offset; offset += 1
		self.llm.resize_token_embeddings(offset)
		
		hs = self.llm.config.hidden_size
		v = self.tokenizer.config.codebook_vocab_size
		self.num_chunks = self.tokenizer.config.codebook_num_chunks
		self.llm.lm_head = Projector(hs, self.num_chunks * v).to(dtype)
		self.pos_embed = LearnedPosEmbed(
			dim=hs, centered=False, normalized=False,
			max_axial_lengths=[config.max_seq_len + 2]
		).to(dtype)

	def forward(
		self, cls, tokens, cond_drop=None,
		token_mask=None, use_cache=False
	):
		b, l, nc = tokens.size()
		bos_token = cls.new_full((b, 1, nc), self.bos_token)
		cls_token = cls.view(b, 1, 1).expand(b, 1, nc) + self.cls_token_offset
		if cond_drop is not None:
			cls_token[cond_drop] = self.null_token
		
		if token_mask is None:
			token_mask = torch.ones(b, l).bool().to(tokens.device)
		token_mask = token_mask & (tokens >= 0).all(dim=-1)
		img_tokens = tokens + self.img_token_offset
		img_tokens[~token_mask] = self.pad_token

		input_tokens = torch.cat([bos_token, cls_token, img_tokens], dim=1)
		attn_mask = torch.cat([token_mask.new_ones(b, 2), token_mask], dim=1)

		_input_embs_ = []
		for i in range(nc):
			full = self.llm.get_input_embeddings()(input_tokens[..., i])
			_input_embs_.append(full.unflatten(-1, (nc, -1))[..., i, :])
		input_embs = torch.cat(_input_embs_, dim=-1)
		input_embs = self.pos_embed(input_embs, input_embs.size(1))
		
		out = self.llm.model(
			inputs_embeds=input_embs, attention_mask=attn_mask,
			use_cache=use_cache, return_dict=True
		)['last_hidden_state']
		return self.llm.lm_head(out).unflatten(-1, (nc, -1))

	@torch.no_grad()
	def generate_tokens(
		self, cls, max_tokens, h, w, guidance_scale=1.0,
		temperature=1.0, top_k=0, top_p=1.0, num_denoise_steps=25
	):
		self.eval()
		max_tokens = clamp(max_tokens, 1, self.config.max_seq_len)
		b, nc = cls.size(0), self.num_chunks
		device = next(self.parameters()).device

		aug_cls = torch.cat([cls, cls], dim=0)
		cond_drop = torch.cat([torch.zeros(b), torch.ones(b)], dim=0)
		cond_drop = cond_drop.bool().to(device)
		tokens = torch.empty(b, 0, nc).to(device).long()
		
		for _ in range(max_tokens):
			aug_tokens = torch.cat([tokens, tokens], dim=0)
			aug_logits = self(
				cls=aug_cls, tokens=aug_tokens,
				cond_drop=cond_drop, use_cache=True
			)[:, -1:]
			c_logits, uc_logits = (aug_logits / temperature).chunk(2, dim=0)
			logits = uc_logits + guidance_scale * (c_logits - uc_logits)
			
			if top_k > 0:
				values, _ = logits.topk(min(top_k, logits.size(-1)), dim=-1)
				logits[logits < values[..., -1:]] = float('-inf')
			
			if top_p < 1.0:
				sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
				prob = sorted_logits.softmax(dim=-1)
				mask = prob.cumsum(dim=-1) > top_p
				mask[..., 1:] = mask[..., :-1].clone()
				mask[..., 0] = False
				sorted_logits[mask] = float('-inf')
				logits = torch.zeros_like(logits)
				logits.scatter_(-1, sorted_idx, sorted_logits)

			probs = logits.softmax(dim=-1)
			token = probs.flatten(0, -2).multinomial(1).view(*probs.size()[:-1])
			tokens = torch.cat([tokens, token], dim=1)

		return tokens

	@torch.no_grad()
	def generate(
		self, cls, max_tokens, h, w, guidance_scale=1.0,
		temperature=1.0, top_k=0, top_p=1.0, num_denoise_steps=25
	):
		tokens = self.generate_tokens(
			cls=cls, max_tokens=max_tokens, h=h, w=w,
			guidance_scale=guidance_scale, temperature=temperature,
			top_k=top_k, top_p=top_p, num_denoise_steps=num_denoise_steps
		)
		imgs = self.tokenizer.decode_tokens(tokens, h, w, num_denoise_steps)
		return img_m1p1_to_01(imgs)
