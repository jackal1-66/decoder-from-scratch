# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-21

### Added

- PyTorch model: fused attention through `F.scaled_dot_product_attention`, selected by
  `Decoder(config, use_fast_kernels=True)` (the default) as in the MLX model.
- Compiled decoding in both frameworks: `generate(..., compiled=True)` runs the decoding
  step through `torch.compile` or `mx.compile`. `KVCache(..., fixed_shape=True)` keeps the
  cache at `max_seq_len` positions, and the model accepts the position as a tensor or
  array, so one compiled step serves every position.
- `decoder-benchmark` times PyTorch without the fused attention and compiled generation
  in both frameworks.
- Prompts of different lengths in one batch, in both frameworks: `left_pad(prompts)` and
  `generate(..., pad=pad)`; padding tokens are masked, and each row gives the tokens of
  its prompt generated alone.
- `scripts/mlx_quantization.py`: weight size, bits per byte, logit change and speed of a
  trained MLX model in float16 and with 8- and 4-bit quantisation (`nn.quantize`).
- `python -m decoder.train --deterministic`: deterministic CUDA kernels, so that two runs
  with the same seed give the same weights bit for bit (about 7% slower on a V100).
- `--config` for pretraining in both trainers: the model fields to change from `Config()`,
  as JSON, e.g. `--config '{"d_model": 192, "n_layers": 4}'`.
- Speculative decoding in both frameworks: `speculative_generate(target, draft, prompt, ...)`
  in `decoder.speculative` and `decoder_mlx.speculative`. A draft model proposes tokens and
  the target checks them in one pass; greedy output equals the target's, and sampling
  keeps the target's distribution exactly. `scripts/speculative_decoding.py` measures the
  acceptance rate and speed-up with trained models (`--threads` fixes the CPU threads).
- `--warmup-steps`, `--eval-every` and `--eval-windows` in both trainers.
- `scripts/scaling_study.py`: trains five sizes from 0.1M to 9.5M parameters at 20 tokens
  per parameter and fits held-out bits per byte to E + A / N^α.
- `decoder.tokenizer`: byte-level byte-pair encoding trained from scratch (GPT-2-style
  word splitting, deterministic ties), with `python -m decoder.tokenizer train`.
- `python -m decoder.train pretrain --tokenizer bpe.json` (PyTorch trainer): trains on
  token ids and still reports bits per byte, dividing the summed loss by the bytes the
  target tokens cover, on the same held-out bytes as a byte-level model.
- `scripts/tokenizer_experiment.py`: the same model and number of steps with bytes and
  with BPE vocabularies of 512 to 4,096 tokens.

### Changed

- `load_bytes` builds the tensor from a buffer: 2 s instead of 12 s for 100 MB.
- The attention mask is built once per forward pass in `Decoder` and passed to every
  layer.

### Fixed

- PyTorch model called with `start > 0` and no cache: the mask assumed the keys started
  at position 0, so queries could see later positions.
- MLX `generate` with a quantised model: the KV cache took the embedding's dtype, which
  quantisation turns into packed `uint32`, and cached generation produced garbage.

## [0.2.0] - 2026-11-23

### Added

- `decoder_mlx`: an MLX implementation of the decoder, installed with the `mlx` extra
  (`pip install "decoder-from-scratch[mlx]"`). Same `Config` and parameter names as the
  PyTorch model; RoPE and attention written out explicitly and through `mx.fast` kernels
  (the default), KV cache, sampling with explicit PRNG keys, LoRA with merge and unmerge.
- MLX checkpoints: safetensors with the config and a format version in the metadata.
- `decoder-convert`: converts checkpoints between PyTorch (`.pt`) and MLX (`.safetensors`)
  in both directions, bit for bit, after validating config, names, shapes and dtypes;
  never leaves partial output.
- `python -m decoder_mlx.train`: pretraining and fine-tuning (full or LoRA) in MLX, with
  checkpointing and exact resume (`--resume`).
- `decoder-benchmark`: times PyTorch and MLX (forward pass, `mx.compile`, with and without
  the `mx.fast` kernels, generation with and without the cache) and writes JSON and a
  Markdown table.
- `scripts/mlx_equivalence.py` and `scripts/compare_training.py`: the measurements behind
  the equivalence results in the README.
- `decoder.config` (framework-free `Config`, re-exported by `decoder.model`),
  `decoder.train.eval_batches`, and `TrainConfig.log_every`, which logs the training loss.
- Gradient accumulation in both trainers: `TrainConfig.grad_accum` and `--grad-accum N`
  split each batch into N micro-batches; the update is that of the full batch.
- CI jobs for the MLX tests, for the PyTorch package without MLX, and for the minimum
  supported versions (torch 2.4.1, numpy 2.0.2, mlx 0.32.4).

### Changed

- `Config` rejects non-positive sizes, `dropout` outside [0, 1) and non-positive
  `rope_base` or `norm_eps`, instead of failing later or not at all.
- `decoder.train` reports progress through `logging` instead of `print`, and `log.jsonl`
  also contains `train_bpb` records every `log_every` steps (default 50).
- CI installs torch from the CPU index only, so pip cannot pick a CUDA build from PyPI.
- Tests treat warnings as errors.

### Fixed

- `python -m decoder.train` seeds the model and LoRA initialisation with `--seed`; before,
  only the batches were seeded, so two runs with the same seed started from different weights.
- `decoder.train` closes `log.jsonl` when training raises or is interrupted.

## [0.1.0]

### Added

- Decoder-only transformer in PyTorch (RMSNorm, RoPE, grouped-query attention, SwiGLU,
  tied head, KV cache), sampling, LoRA, byte-level training, property tests, and the
  generation and fine-tuning experiments.
