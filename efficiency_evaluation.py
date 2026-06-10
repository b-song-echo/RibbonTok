import gc
import os
import site
import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from utils.config import ImageTokenizerConfig


def disable_user_site_packages():
	os.environ['PYTHONNOUSERSITE'] = '1'
	site.ENABLE_USER_SITE = False
	user_site = site.getusersitepackages()
	user_site = [user_site] if isinstance(user_site, str) else user_site
	user_site = [os.path.abspath(p) for p in user_site]
	sys.path[:] = [
		p for p in sys.path
		if not any(os.path.abspath(p).startswith(u) for u in user_site)
	]
	for name in list(sys.modules):
		if name == 'bitsandbytes' or name.startswith('bitsandbytes.'):
			del sys.modules[name]


def disable_diffusers_bitsandbytes():
	try:
		from diffusers.utils import import_utils
	except Exception:
		return
	import_utils._bitsandbytes_available = False
	import_utils._bitsandbytes_version = 'N/A'
	if hasattr(import_utils.is_bitsandbytes_version, 'cache_clear'):
		import_utils.is_bitsandbytes_version.cache_clear()


# /home/hadoop-intelligence-studio/dolphinfs_ssd_hadoop-intelligence-studio/songbaijun/data/models/FlexTok_d12_d12_IN1k
# /home/hadoop-intelligence-studio/dolphinfs_ssd_hadoop-intelligence-studio/songbaijun/data/models/FlexTok_d18_d18_IN1K
# /home/hadoop-intelligence-studio/dolphinfs_ssd_hadoop-intelligence-studio/songbaijun/data/models/FlexTok_d18_d28_IN1k
PRETRAINED_FLEXTOK_DIR = "/home/hadoop-intelligence-studio/dolphinfs_ssd_hadoop-intelligence-studio/songbaijun/data/models/FlexTok_d18_d28_IN1k"
QUANT_DIM = 256
QUANT_PER_SLOT_PROJ = False
CODEBOOK_NUM_CHUNKS = 4
CODEBOOK_VOCAB_SIZE = 16384
CODEBOOK_NORMALIZED = True
CODEBOOK_USE_EMA = True
CODEBOOK_EMA_DECAY = 0.995

NUM_DRY_RUNS = 100
NUM_RUNS = 200
IMG_SIZE = 256
KEEP_K_TOKENS = 256
NUM_DENOISE_STEPS = 25

ALLOW_TF32 = True


def format_count(n):
	return f'{n:,}'


def format_bytes(n):
	for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
		if abs(n) < 1024 or unit == 'TB':
			return f'{n:.2f} {unit}'
		n /= 1024


def format_flops(n):
	for unit in ['FLOPs', 'KFLOPs', 'MFLOPs', 'GFLOPs', 'TFLOPs']:
		if abs(n) < 1000 or unit == 'TFLOPs':
			return f'{n:.2f} {unit}'
		n /= 1000


def iter_unique_tensors(tensors):
	seen = set()
	for tensor in tensors:
		if id(tensor) in seen:
			continue
		seen.add(id(tensor))
		yield tensor


def get_tensors(obj, method_name):
	method = getattr(obj, method_name, None)
	if not callable(method):
		return []
	return list(iter_unique_tensors(method()))


def parameter_stats(params):
	return {
		'params': sum(p.numel() for p in params),
		'bytes': sum(p.numel() * p.element_size() for p in params),
	}


def unique_parameters(module):
	return get_tensors(module, 'parameters')


def print_table(title, headers, rows):
	widths = [len(h) for h in headers]
	for row in rows:
		for i, cell in enumerate(row):
			widths[i] = max(widths[i], len(str(cell)))
	line = '  '.join('-' * w for w in widths)
	print(f'\n{title}')
	print('  '.join(h.ljust(widths[i]) for i, h in enumerate(headers)))
	print(line)
	for row in rows:
		print('  '.join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))


def print_static_summary(model):
	total_params = unique_parameters(model)
	vit_params = unique_parameters(model.encoder)
	dit_params = unique_parameters(model.decoder)
	vit_ids = {id(p) for p in vit_params}
	dit_ids = {id(p) for p in dit_params}
	other_params = [p for p in total_params if id(p) not in vit_ids and id(p) not in dit_ids]
	groups = [
		('ViT', type(model.encoder).__name__, vit_params),
		('DiT', type(model.decoder).__name__, dit_params),
		('others', 'total - ViT - DiT', other_params),
		('total', type(model).__name__, total_params),
	]
	rows = []
	for name, module_type, params in groups:
		stats = parameter_stats(params)
		rows.append([
			name,
			module_type,
			format_count(stats['params']),
			format_bytes(stats['bytes']),
		])
	print_table(
		'Parameter Summary',
		['component', 'type', 'params', 'param_size'],
		rows
	)
	print(f'\nimage_patch_size: {model.image_patch_size}')
	print(f'max_tokens: {model.max_tokens}')
	print(f'img_max_height: {model.img_max_height}')
	print(f'img_max_width: {model.img_max_width}')


def build_model():
	disable_user_site_packages()
	disable_diffusers_bitsandbytes()
	from models.image_tokenizer import ImageTokenizer

	config = ImageTokenizerConfig(
		pretrained_flextok_dir=PRETRAINED_FLEXTOK_DIR,
		quant_dim=QUANT_DIM,
		quant_per_slot_proj=QUANT_PER_SLOT_PROJ,
		codebook_num_chunks=CODEBOOK_NUM_CHUNKS,
		codebook_vocab_size=CODEBOOK_VOCAB_SIZE,
		codebook_normalized=CODEBOOK_NORMALIZED,
		codebook_use_ema=CODEBOOK_USE_EMA,
		codebook_ema_decay=CODEBOOK_EMA_DECAY,
	)
	model = ImageTokenizer(config)
	model.eval()
	return model


def make_fake_image(device):
	return torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device).clamp(-1, 1)


def make_fake_tokens(model, device):
	num_tokens = model.get_num_tokens(IMG_SIZE, IMG_SIZE)
	return torch.randint(
		low=0,
		high=CODEBOOK_VOCAB_SIZE,
		size=(1, num_tokens, CODEBOOK_NUM_CHUNKS),
		device=device,
		dtype=torch.long
	)


def tokenize(model, image):
	return model.encode_tokens(image)


def detokenize(model, tokens):
	keep_k = min(KEEP_K_TOKENS, tokens.size(1))
	return model.decode_tokens(
		tokens=tokens,
		h=IMG_SIZE,
		w=IMG_SIZE,
		num_steps=NUM_DENOISE_STEPS,
		keep_k=keep_k
	)


def cuda_memory_snapshot():
	return {
		'allocated': torch.cuda.memory_allocated(),
		'reserved': torch.cuda.memory_reserved(),
		'max_allocated': torch.cuda.max_memory_allocated(),
		'max_reserved': torch.cuda.max_memory_reserved(),
	}


def profile_flops(name, run_once):
	activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
	print(f'\nProfiling {name} FLOPs...')
	torch.cuda.synchronize()
	with profile(activities=activities, with_flops=True, record_shapes=False, profile_memory=False) as prof:
		with torch.inference_mode():
			out = run_once()
		torch.cuda.synchronize()
	del out
	flops = sum(event.flops or 0 for event in prof.key_averages())
	return flops


def benchmark(name, run_once, baseline_allocated):
	with torch.inference_mode():
		print(f'\nRunning {NUM_DRY_RUNS} {name} dry runs...')
		for _ in range(NUM_DRY_RUNS):
			out = run_once()
		torch.cuda.synchronize()
		del out
		gc.collect()
		torch.cuda.empty_cache()

		print(f'Running {NUM_RUNS} measured {name} runs...')
		latencies = []
		peak_allocated = []
		peak_reserved = []
		for _ in range(NUM_RUNS):
			torch.cuda.reset_peak_memory_stats()
			torch.cuda.synchronize()
			start = torch.cuda.Event(enable_timing=True)
			end = torch.cuda.Event(enable_timing=True)
			start.record()
			out = run_once()
			end.record()
			torch.cuda.synchronize()
			latencies.append(start.elapsed_time(end))
			peak_allocated.append(torch.cuda.max_memory_allocated())
			peak_reserved.append(torch.cuda.max_memory_reserved())
			del out
	return {
		'latency_mean_ms': statistics.mean(latencies),
		'latency_median_ms': statistics.median(latencies),
		'latency_std_ms': statistics.stdev(latencies) if len(latencies) > 1 else 0,
		'peak_allocated_mean': statistics.mean(peak_allocated),
		'peak_allocated_max': max(peak_allocated),
		'peak_extra_allocated_mean': max(0, statistics.mean(peak_allocated) - baseline_allocated),
		'peak_extra_allocated_max': max(0, max(peak_allocated) - baseline_allocated),
		'peak_reserved_mean': statistics.mean(peak_reserved),
		'peak_reserved_max': max(peak_reserved),
	}


def metric_value(metrics_by_name, name, key, formatter=lambda x: x):
	value = metrics_by_name[name].get(key)
	if value is None:
		return 'N/A'
	return formatter(value)


def print_efficiency_summary(flops_by_name, baseline_memory, metrics_by_name):
	rows = [
		[
			'estimated_flops',
			format_flops(flops_by_name['tokenization']) if flops_by_name['tokenization'] is not None else 'N/A',
			format_flops(flops_by_name['detokenization']) if flops_by_name['detokenization'] is not None else 'N/A',
		],
		[
			'latency_mean_ms',
			metric_value(metrics_by_name, 'tokenization', 'latency_mean_ms', lambda x: f'{x:.3f}'),
			metric_value(metrics_by_name, 'detokenization', 'latency_mean_ms', lambda x: f'{x:.3f}'),
		],
		[
			'latency_median_ms',
			metric_value(metrics_by_name, 'tokenization', 'latency_median_ms', lambda x: f'{x:.3f}'),
			metric_value(metrics_by_name, 'detokenization', 'latency_median_ms', lambda x: f'{x:.3f}'),
		],
		[
			'latency_std_ms',
			metric_value(metrics_by_name, 'tokenization', 'latency_std_ms', lambda x: f'{x:.3f}'),
			metric_value(metrics_by_name, 'detokenization', 'latency_std_ms', lambda x: f'{x:.3f}'),
		],
		[
			'peak_allocated_mean',
			metric_value(metrics_by_name, 'tokenization', 'peak_allocated_mean', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_allocated_mean', format_bytes),
		],
		[
			'peak_allocated_max',
			metric_value(metrics_by_name, 'tokenization', 'peak_allocated_max', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_allocated_max', format_bytes),
		],
		[
			'peak_extra_allocated_mean',
			metric_value(metrics_by_name, 'tokenization', 'peak_extra_allocated_mean', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_extra_allocated_mean', format_bytes),
		],
		[
			'peak_extra_allocated_max',
			metric_value(metrics_by_name, 'tokenization', 'peak_extra_allocated_max', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_extra_allocated_max', format_bytes),
		],
		[
			'peak_reserved_mean',
			metric_value(metrics_by_name, 'tokenization', 'peak_reserved_mean', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_reserved_mean', format_bytes),
		],
		[
			'peak_reserved_max',
			metric_value(metrics_by_name, 'tokenization', 'peak_reserved_max', format_bytes),
			metric_value(metrics_by_name, 'detokenization', 'peak_reserved_max', format_bytes),
		],
	]
	config_rows = [
		['input_shape', f'1 x 3 x {IMG_SIZE} x {IMG_SIZE}'],
		['keep_k_tokens', KEEP_K_TOKENS],
		['num_denoise_steps', NUM_DENOISE_STEPS],
		['num_dry_runs', NUM_DRY_RUNS],
		['num_runs', NUM_RUNS],
		['baseline_allocated', format_bytes(baseline_memory['allocated'])],
		['baseline_reserved', format_bytes(baseline_memory['reserved'])],
	]
	print_table('Benchmark Config', ['metric', 'value'], config_rows)
	print_table('Inference Efficiency', ['metric', 'tokenization', 'detokenization'], rows)


def main():
	if not torch.cuda.is_available():
		raise RuntimeError('This benchmark expects one CUDA GPU.')

	torch.set_grad_enabled(False)
	torch.backends.cudnn.benchmark = True
	if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
		torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
	if hasattr(torch.backends.cudnn, 'allow_tf32'):
		torch.backends.cudnn.allow_tf32 = ALLOW_TF32

	device = torch.device('cuda')
	print(f'pretrained_flextok_dir: {PRETRAINED_FLEXTOK_DIR}')
	print(f'device: {torch.cuda.get_device_name(device)}')
	print(f'allow_tf32: {ALLOW_TF32}')

	model = build_model().to(device)
	image = make_fake_image(device)
	tokens = make_fake_tokens(model, device)
	run_tokenize = lambda: tokenize(model, image)
	run_detokenize = lambda: detokenize(model, tokens)

	print_static_summary(model)

	with torch.inference_mode():
		out = run_tokenize()
		torch.cuda.synchronize()
		del out
		out = run_detokenize()
		torch.cuda.synchronize()
		del out

	torch.cuda.empty_cache()
	torch.cuda.reset_peak_memory_stats()
	baseline_memory = cuda_memory_snapshot()

	flops_by_name = {}
	for name, run_once in [
		('tokenization', run_tokenize),
		('detokenization', run_detokenize),
	]:
		try:
			flops_by_name[name] = profile_flops(name, run_once)
		except Exception as exc:
			flops_by_name[name] = None
			print(f'\n{name} FLOPs profiling failed: {exc}')
	torch.cuda.empty_cache()

	metrics_by_name = {}
	for name, run_once in [
		('tokenization', run_tokenize),
		('detokenization', run_detokenize),
	]:
		metrics_by_name[name] = benchmark(name, run_once, baseline_memory['allocated'])
	print_efficiency_summary(flops_by_name, baseline_memory, metrics_by_name)


if __name__ == '__main__':
	main()
