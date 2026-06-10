I have implemented a tokenizer in this repo. I want to evaluate its efficiency. Specifically, test the total number of parameters (each individual components), FLOPs, the GPU inference VRAM usage, inference latency.

Implement this as a single python script with no arguments. It is perfectly fine to hard code in this file, because it will only be run once and thrown away. Do not use accelerate, keep this implementation as simple and straightforward as possible. It only run on a single GPU.

The model has the following configs:
```yaml
pretrained_flextok_dir: /home/hadoop-intelligence-studio/dolphinfs_ssd_hadoop-intelligence-studio/songbaijun/data/models/FlexTok_d18_d28_IN1k
quant_dim: 256
quant_per_slot_proj: false
codebook_num_chunks: 4
codebook_vocab_size: 16384
codebook_normalized: true
codebook_use_ema: true
codebook_ema_decay: 0.995
```
Note that I will test out three variants of FlexTok by changing `pretrained_flextok_dir`. Other settings will stay unchanged.

The inference has the following configs:
```yaml
num_dry_runs: 100
num_runs: 200
img_size: 256
keep_k_tokens: 256
num_denoise_steps: 25
```
Note that `num_dry_tuns` indicates the number of runs before tracking inference latency, which is used to warm up GPU.

Evaluate inference latency and peak memory usage one image at a time, averaged over `num_runs`. There is no need to load any weights apart from FlexTok. For images, simply create “fake” images, because I’m only evaluating efficiency here.

Finally, print static model summary and inference efficacy.