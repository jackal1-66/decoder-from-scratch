# decoder-from-scratch
Developed with the assistance of AI coding tools.

A decoder-only transformer written from scratch in PyTorch, covering the mechanisms that
matter in practice: causal attention with rotary embeddings and grouped-query heads,
RMSNorm and SwiGLU, a KV cache, temperature/top-k/top-p sampling, and a LoRA layer with
merge/unmerge. Every mechanism has a test that checks the *property* it is supposed to
have (causality, cache equivalence, relative-position invariance, identity at LoRA
initialisation), not just shapes. Three small experiments on one V100 measure the claims
people usually make about them.

An MLX implementation (`decoder_mlx`) computes the same function: same configuration, same
parameter names, checkpoints that convert bit for bit, and tests that the two agree
to float32 precision, in inference and in training.

| File | Content |
|---|---|
| `src/decoder/config.py` | `Config`, shared by both implementations |
| `src/decoder/model.py` | RMSNorm, RoPE, causal GQA attention, SwiGLU, pre-norm blocks, tied head, KV cache |
| `src/decoder/sampling.py` | greedy / temperature / top-k / top-p, generation with or without the cache |
| `src/decoder/lora.py` | `LoRALinear` (merge, unmerge) and `apply_lora` |
| `src/decoder/train.py` | byte-level pretraining and fine-tuning (full or LoRA), fp16 on Volta |
| `src/decoder_mlx/` | the same five modules in MLX, plus `checkpoint.py`, `convert.py` (`decoder-convert`) and `benchmark.py` (`decoder-benchmark`) |
| `scripts/` | generation benchmark; LoRA vs full fine-tuning experiment; PyTorch/MLX equivalence and training comparison; MLX quantisation |

## Installation

```bash
pip install decoder-from-scratch            # PyTorch only
pip install "decoder-from-scratch[mlx]"     # adds MLX
```

Python 3.11+ (CI runs 3.12), torch 2.4+; the `mlx` extra needs MLX 0.32.4+ and numpy 2.0+
(CI tests these minimum versions of torch, numpy and MLX). The PyTorch package does not import MLX; importing
`decoder_mlx` without it raises an `ImportError` that says what to install.

On macOS, MLX runs on the Apple-silicon GPU (Metal). On Linux the extra installs MLX's CPU
backend, which compiles some kernels at run time and therefore needs a C++ compiler
(`g++`) on the machine. MLX also has a CUDA backend (`pip install "mlx[cuda12]"`), but its
wheels contain no kernels for older GPUs: on a Tesla V100 (compute capability 7.0) the
first kernel launch fails with "no kernel image is available for execution on the device".

For development, install torch from the index that matches your hardware first, so that
pip cannot replace it with a build for another CUDA version:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu
pip install -e ".[dev,mlx]"
ruff check . && ruff format --check . && mypy && pytest
```

## Usage

PyTorch training, as before (`--help` lists the options):

```bash
python -m decoder.train pretrain --text data/shakespeare.txt --out runs/pretrain --steps 1000
```

`--seed` fixes the initial weights and the batches. On a GPU that is not enough for the same
weights twice, because some CUDA backward kernels add up their results in whatever order
the threads finish; `--deterministic` selects deterministic kernels, at about 7% of the
training time.

Convert a checkpoint to MLX and back. Config, tensor names, shapes and dtypes are checked
before anything is written; an error lists every problem and leaves no partial file:

```bash
decoder-convert torch-to-mlx runs/pretrain/model.pt runs/pretrain/model.safetensors
decoder-convert mlx-to-torch runs/pretrain/model.safetensors model.pt [--overwrite]
```

Generate with MLX. Sampling with `temperature > 0` takes an explicit PRNG key, and the same
key gives the same text:

```python
from pathlib import Path

import mlx.core as mx

from decoder_mlx.checkpoint import load_model
from decoder_mlx.sampling import generate

model = load_model(Path("runs/pretrain/model.safetensors"))
model.eval()
prompt = mx.array([list(b"ROMEO:\n")], dtype=mx.int32)
tokens = generate(
    model, prompt, max_new_tokens=200, temperature=0.8, top_k=40, key=mx.random.key(0)
)
print(bytes(tokens[0].tolist()).decode("utf-8", errors="replace"))
```

Prompts of different lengths go in one batch, left-padded; the padding is masked and each
row gives the tokens of its prompt generated alone. `compiled=True` compiles the decoding
step (`torch.compile`, `mx.compile`; the first call compiles). `decoder_mlx.sampling` has
the same `left_pad` and arguments:

```python
import torch

from decoder.model import Config, Decoder
from decoder.sampling import generate, left_pad

device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = torch.load("runs/pretrain/model.pt", map_location=device, weights_only=True)
model = Decoder(Config(**checkpoint["config"])).to(device)
model.load_state_dict(checkpoint["model"])
tokens, pad = left_pad([list(b"ROMEO:\n"), list(b"To be, or not")])
out = generate(model, tokens.to(device), 100, temperature=0.0, pad=pad, compiled=True)
for row, n in zip(out.tolist(), pad.tolist()):
    print(bytes(row[n:]).decode("utf-8", errors="replace"))
```

Quantise an MLX model to 8 or 4 bits with `mlx.nn.quantize(model, group_size=64, bits=4)`:
every linear layer and the embedding, which is also the output head, store integer
weights with a scale and offset per group of 64. `scripts/mlx_quantization.py` measures
what that costs (see [Quantisation](#quantisation)).

LoRA in MLX: `apply_lora` freezes everything else, `nn.value_and_grad` then differentiates
the adapters only, and `merge` folds them into the base weights:

```python
import mlx.nn as nn
import mlx.optimizers as optim

from decoder_mlx.lora import LoRALinear, apply_lora

apply_lora(model, rank=8, alpha=16.0)
optimizer = optim.AdamW(learning_rate=1e-3, bias_correction=True)


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")


x = mx.array([list(b"To be, or not to be")], dtype=mx.int32)
loss, grads = nn.value_and_grad(model, loss_fn)(model, x[:, :-1], x[:, 1:])
optimizer.update(model, grads)
mx.eval(model.parameters(), optimizer.state)

for _, module in model.named_modules():
    if isinstance(module, LoRALinear):
        module.merge()  # inference now costs what the base model costs
```

Train in MLX with the recipe of `decoder.train` (same batches, schedule and optimiser).
The full training state is saved at every evaluation, and `--resume` continues exactly
where an interrupted run stopped. `--grad-accum N` (in both trainers) processes each batch
of 64 windows as N micro-batches and averages their gradients: the same update, with the
activations of one micro-batch alive at a time. The tests check that the gradients and the
loss curve match those of the whole batch to within 1e-5.

```bash
python -m decoder_mlx.train pretrain --text data/shakespeare.txt --out runs/mlx-pretrain
python -m decoder_mlx.train pretrain --text data/shakespeare.txt --out runs/mlx-pretrain --resume
python -m decoder_mlx.train finetune --init runs/mlx-pretrain/model.safetensors \
    --text data/alice.txt --gutenberg --lora-rank 8 --out runs/mlx-lora-r8
```

Benchmark both frameworks on the current machine (`--config` takes a JSON `Config`):

```bash
decoder-benchmark --out benchmark.json --markdown benchmark.md
```

## Results (one Tesla V100, all from the scripts in `scripts/`)

- **Pretraining**, 9.5M parameters on Tiny Shakespeare: 1.978 bits/byte on held-out text
  after 1,000 steps with `--seed 0 --deterministic` (67 s). A second run gives the same
  weights bit for bit. Without `--deterministic`, two runs with the same seed ended at 1.985
  and 1.975 (62.5 s each): the varying order of the GPU's additions is amplified by
  training, and the spread is the noise in any single figure. An earlier, unseeded
  3,000-step run overfit after step 1,000, reaching 2.514.
- **KV cache:** no speed-up for the small model (each step is about 6 ms of launch overhead
  whatever its length). 5.0× for a 136M-parameter model at batch 8 and 1,024 new tokens,
  where recomputing the prefix dominates.
- **LoRA vs full fine-tuning** (Shakespeare → Alice, learning rate chosen on dev, 3 seeds):
  full fine-tuning reached 1.821 bits/byte on Alice-test and forgot less (Shakespeare
  2.461) than LoRA r=8 (1.919 / 2.884). LoRA at a 10× lower rate forgot least (2.378) but
  learned least (2.008). Higher LoRA rank forgot monotonically more.

The numbers come from `scripts/benchmark_generation.py`, `scripts/finetune_experiment.py`
and the training logs written by `python -m decoder.train`.

## PyTorch and MLX compute the same function

Measured on CPU in float32 (MLX 0.32.4, torch 2.14.1), with `scripts/mlx_equivalence.py`:
the PyTorch weights are converted to MLX and both models score the same tokens. A float64
PyTorch run is the reference, so each framework's own float32 rounding error can be
compared with the difference between them.

| Max logit difference (9.5M parameters, 8 × 256 tokens) | random weights | trained weights, held-out text |
|---|---|---|
| PyTorch fp32 vs fp64 | 3.1e-6 | 2.0e-5 |
| MLX fp32 vs fp64 | 2.9e-6 | 2.8e-5 |
| **PyTorch fp32 vs MLX fp32** | **2.9e-6** | **2.6e-5** (1.3e-6 of the largest logit) |
| greedy generation, 8 × 100 tokens | identical | identical |

The frameworks differ from each other by as much as each differs from the exact result:
about 10 float32 units in the last place. The tests therefore require agreement within
1e-5 of the largest logit, which is 5× the largest difference measured on the test
configuration, while the wrong RoPE layout misses it 100,000-fold. They also check that
cached and uncached generation agree, that LoRA is the identity at initialisation and
agrees across frameworks merged and unmerged, and that converting PyTorch → MLX → PyTorch
reproduces every tensor bit for bit in float32, float16 and bfloat16.

Implementation conventions that matter for this:

- **RoPE layout.** Both models rotate the dimension pairs (i, i + D/2) ("half-split").
  That is `mx.fast.rope(..., traditional=False)`; `traditional=True` rotates adjacent pairs
  (2i, 2i + 1) and gives a different model without any error.
- **Causal mask with a cache.** With T new queries and S cached plus new keys, query i sees
  keys up to S − T + i, the bottom-right alignment of `mask="causal"` in
  `mx.fast.scaled_dot_product_attention`.
- **Fast kernels.** Both models implement attention explicitly and through fused kernels
  (the default, `use_fast_kernels=True`): `F.scaled_dot_product_attention` in PyTorch,
  `mx.fast` RoPE and attention in MLX. The tests check that both paths agree, with and
  without a cache. `is_causal=True` in PyTorch aligns the mask top-left, which is wrong
  once there is a cache, so it is used only without one. MLX's fused attention has no
  dropout, so training with attention dropout uses the explicit path there.
- **Tied head.** MLX has no shared parameters; the head is `embed.as_linear`. The converter
  checks that the PyTorch head equals the embedding and restores the sharing on the way back.
- **Adam.** `mlx.optimizers.Adam(W)` defaults to `bias_correction=False`; PyTorch always
  corrects. `decoder_mlx.train` sets it, which makes the two optimisers the same formula.

### Training

`scripts/compare_training.py` trains the same model in both frameworks from the same
initial weights on the same batches: 1,000 steps on Tiny Shakespeare, float32 on CPU, no
dropout, the full schedule of `decoder.train` (warm-up, cosine decay, AdamW, gradient
clipping). As a control, PyTorch is also trained from initial weights multiplied by
(1 + 1e-7 · noise), a perturbation the size of float32 rounding. The model is the small
configuration (d_model 128, 4 layers, 0.82M parameters) because MLX's CPU build is slow on
this machine (see [Benchmarks](#benchmarks)): 9.6 s per step against 0.08 s for PyTorch,
and about 450 s per step for the 9.5M model.

| 1,000 steps, 0.82M parameters | PyTorch vs MLX | PyTorch vs perturbed PyTorch |
|---|---|---|
| largest relative loss difference, steps 1–10 | 1.8e-6 | 8.8e-8 |
| largest relative loss difference, all steps | 4.9e-6 | 1.4e-6 |
| relative loss difference at step 1,000 | 6.9e-7 | 1.7e-7 |
| relative distance between final weights | 4.7e-5 | 1.2e-5 |
| validation bits per byte | 2.199348 vs 2.199344 | 2.199348 vs 2.199348 |

The two curves never differ by more than 1e-5 of the loss. The difference starts at the
size of the forward-pass difference in the table above and does not grow with training:
it is smallest at the last step. Training amplifies rounding differences, as the control
shows (a 1e-7 change to the weights becomes a 1.2e-5 change after 1,000 steps), and MLX
starts from larger ones, since each step's gradients already differ by float32 rounding;
the outcome is the same model to within 4e-6 bits per byte. The tests run the same
comparison for 20 steps, with a 1e-5 tolerance.

The bits-per-byte figure is not comparable with the 9.5M-parameter result above
(1.978): this model is about 12 times smaller.

## Benchmarks

`decoder-benchmark`, run twice on this machine: once with PyTorch on the GPU (the default)
and once with `--torch-device cpu`. Same weights, float32, the 9.5M-parameter model;
median of 5 runs after 2 warm-up runs, with every interquartile range below 2% of the
median. Xeon Gold 6132 (28 cores), Tesla V100, PyTorch 2.14.1, MLX 0.32.4 on CPU.

| median time (batch 8) | PyTorch, V100 | PyTorch, CPU | MLX, CPU |
|---|---:|---:|---:|
| forward, 256 tokens | 7.0 ms | 91.8 ms | 22.7 s |
| forward, written-out attention (`use_fast_kernels=False`) | 8.0 ms | 138 ms | 22.7 s |
| forward, compiled (`mx.compile`) | – | – | 22.7 s |
| generate 64 tokens, KV cache | 316 ms | 420 ms | 5.7 s |
| generate 64 tokens, KV cache, compiled (`compiled=True`) | 115 ms | 308 ms | 6.1 s |
| generate 64 tokens, no cache | 284 ms | 1,025 ms | 172 s |

(MLX CPU times are from the `--torch-device cpu` run; the other run measured them within 2%.)

These numbers say nothing about MLX on a Mac:

- **This is MLX's slowest configuration.** On Linux, `mlx[cpu]` links the reference BLAS
  that ships in the wheel (`ldd mlx/lib/libmlx.so` lists `libblas.so.3`), not an optimised
  one, and matrix products dominate the time. The MLX times are proportional to the number
  of token positions computed: a forward pass computes 8 × 256 = 2,048, cached generation
  8 × 64 = 512 (a quarter of the time) and uncached generation 8 × (1 + … + 64) = 16,640
  (7.6 times the time). For the same reason `mx.compile`, which fuses element-wise
  operations, changes nothing here, and neither do the `mx.fast` RoPE and attention
  kernels (`use_fast_kernels=False` gives the same time). On Apple silicon, MLX runs on the GPU through Metal.
- **GPU against CPU compares hardware, not frameworks.** The like-for-like comparison is
  the two CPU columns.
- **What carries over is the effect of the KV cache.** It reduces MLX's generation time 30×
  and PyTorch's 2.4× on CPU, where the cost follows the arithmetic. On the V100 it saves
  nothing (316 ms against 284 ms without it): at batch 8 every decoding step is small, and
  both versions spend about 5 ms per token mostly on launching kernels rather than on
  arithmetic.
- **Compiled generation removes most of that overhead.** `compiled=True` preallocates the
  cache to its full length, so every step has the same shapes, and passes the position as
  a tensor rather than a constant: the step is traced once. `torch.compile` then fuses its
  kernels, which makes generation 2.7× faster on the V100 and 1.4× on CPU, with the same
  tokens. `mx.compile` gains nothing on this CPU build (6.1 s against 5.7 s): it fuses only
  element-wise work, and every step now attends to all 256 cache positions.
- **Fused attention** (`F.scaled_dot_product_attention`) takes 13% less time than the
  written-out attention for a PyTorch forward pass on the V100, and 33% less on CPU.

## Quantisation

`scripts/mlx_quantization.py` loads the pretrained model above in MLX four times: float32,
float16, and quantised to 8 and 4 bits with `nn.quantize` (groups of 64, the scale and
offset of each group in float32). Bits per byte are measured on the validation text, the
logit change on 8 × 256 validation tokens, and greedy generation continues 8 validation
prompts of 56 bytes for 200 bytes.

| MLX, CPU | weights | bits/byte | largest logit change | first greedy difference | forward, 8 × 256 |
|---|---:|---:|---:|---:|---:|
| float32 | 38.2 MB | 1.97767 | – | – | 23.2 s |
| float16 | 19.1 MB | 1.97756 | 0.021 | byte 91 | 19.6 s |
| 8-bit | 10.7 MB | 1.97765 | 0.14 | byte 39 | 24.7 s |
| 4-bit | 6.0 MB | 1.97903 | 2.1 | byte 4 | 24.2 s |

(The largest float32 logit is 20.9. "First greedy difference" is the first generated byte
at which any of the 8 continuations leaves the float32 one.)

- **8 bits cost nothing measurable** in bits per byte, and 4 bits cost 0.07%, while the
  weights shrink 3.6× and 6.4×. Not 4× and 8×: every group of 64 weights also stores its
  scale and offset, one extra bit per weight in float32.
- **Greedy text diverges early anyway.** Wherever the two most likely bytes are nearly tied,
  a small change picks the other one, and from there the continuation differs; even
  float16 does so within 200 bytes. Bits per byte, which averages over every position, is
  the measure of quality; identical greedy text is not a realistic target.
- **Speed is not the point on this machine.** The quantised matrix products run on MLX's
  CPU kernels and are no faster. On Apple silicon, generation is usually limited by
  reading the weights from memory, which quantisation reduces.

## Speculative decoding

`speculative_generate` (in `decoder.speculative` and `decoder_mlx.speculative`) lets a
small draft model propose k tokens, which the target model checks in one forward pass.
With greedy decoding the output is the target's own, token for token. With sampling, a
draft token x is kept with probability min(1, p(x)/q(x)) and a rejected one is replaced by
a sample from max(0, p − q), normalised, so every token still follows the target's
distribution exactly (Leviathan et al., 2023; Chen et al., 2023). The tests check both:
greedy output against plain decoding, and the frequencies of whole sampled sequences from
a tiny model against their exact probabilities. MLX gives PyTorch's tokens and statistics.

```python
from decoder.speculative import speculative_generate

tokens, stats = speculative_generate(
    target, draft, prompt, max_new_tokens=200, draft_tokens=2, temperature=0.8, generator=gen
)
print(stats.acceptance_rate, stats.tokens_per_round)
```

`scripts/speculative_decoding.py` measures it with the 9.5M model above as the target and
two drafts trained on the same text for 1,000 steps with `--config`: 0.8M parameters
(2.155 bits/byte) and 0.1M (2.793). One sequence at a time, 8 validation prompts of 56
bytes, 200 new bytes each, on the V100 and on 8 CPU threads (`--threads 8`).

| draft | fraction of draft tokens accepted, greedy, k = 1 / 4 / 8 | at temperature 0.8 |
|---|---|---|
| 0.8M | 0.72 / 0.48 / 0.32 | 0.80 / 0.59 / 0.45 |
| 0.1M | 0.58 / 0.32 / 0.19 | 0.61 / 0.36 / 0.22 |

| draft | device | one step, target / draft | speed-up, greedy, k = 1 / 2 / 4 / 8 | at temperature 0.8 |
|---|---|---|---|---|
| 0.8M | V100 | 4.6 / 3.1 ms | 1.00 / 0.94 / 0.78 / 0.56 | 1.02 / 1.00 / 0.89 / 0.70 |
| 0.8M | CPU | 3.6 / 1.9 ms | 0.95 / 0.95 / 0.87 / 0.67 | 0.96 / 0.99 / 0.94 / 0.74 |
| 0.1M | V100 | 6.2 / 2.3 ms | 1.11 / 1.07 / 0.88 / 0.63 | 1.05 / 1.02 / 0.91 / 0.66 |
| 0.1M | CPU | 3.7 / 1.0 ms | 1.11 / 1.13 / 1.01 / 0.78 | 1.09 / 1.13 / 1.02 / 0.68 |

(The temperature 0.8 acceptance is from the V100; the CPU draws different random numbers
and agrees to within 0.06. Speed-ups compare runs made one after the other; the target's
step took 4.6 and 6.2 ms in the two V100 runs, hours apart.)

- **Most draft tokens are right**, more of them when sampling, and more for the better draft:
  with k = 8 and the 0.8M draft, each target pass yields 3.5 tokens, greedily.
- **It is barely faster, because the draft is barely cheaper.** A round costs k draft
  steps and one target pass. At this size a step costs nearly the same whatever the model:
  on the GPU it is launch overhead, and on the CPU a model 12× smaller is less than twice
  as fast. The 0.8M draft costs half to two thirds of a target step, and its accepted
  tokens only pay for themselves. The 0.1M
  draft costs a quarter of the target on the CPU and gains the most, 13% at k = 2; longer
  drafts lose, as more and more of their tokens are rejected.
- **Where it pays off** is where the target's step is many times the draft's: a target
  large enough that each step is limited by reading its weights, with a draft far smaller.

## Scaling

`scripts/scaling_study.py` trains five models of the same family on enwik8 (the first
100 MB of an English Wikipedia dump; Shakespeare is too small for this), each on 20 bytes
per parameter, the compute-optimal ratio of Hoffmann et al. (2022). The recipe is that of
`decoder.train` (batches of 64 × 256 bytes, learning rate 1e-3, cosine decay), with warm-up
over 10% of the steps, at most 100, and no dropout. Validation is 2,000 windows (512 KB)
of the held-out last 10%. One V100, `--deterministic`.

| size | parameters (without embedding) | d_model × layers | steps | bytes seen | training time | bits/byte | fit |
|---|---:|---|---:|---:|---:|---:|---:|
| 0.1M | 115,008 (98,624) | 64 × 2 | 141 | 2.3M | 3.3 s | 4.196 | 4.202 |
| 0.3M | 320,160 (295,584) | 96 × 3 | 391 | 6.4M | 7.6 s | 2.884 | 2.853 |
| 1.1M | 1,086,880 (1,045,920) | 160 × 4 | 1,327 | 21.7M | 31 s | 1.994 | 2.041 |
| 3.8M | 3,754,752 (3,689,216) | 256 × 5 | 4,584 | 75.1M | 178 s | 1.673 | 1.638 |
| 9.5M | 9,540,480 (9,442,176) | 384 × 6 | 11,647 | 190.8M | 756 s | 1.467 | 1.476 |

The fit, by least squares over the non-embedding parameters N (Kaplan et al., 2020), is
bits/byte = 1.24 + 1710 · N^−0.55, with an rms error of 0.030.

- **Along the compute-optimal line the loss keeps falling** with size: from 4.20 to 1.47
  bits/byte for 7,900 times the compute
  (6 · N · bytes: 1.4 × 10^12 to 1.1 × 10^16 FLOPs).
- **The exponent, 0.55, is much steeper than published ones** (0.34 for N in Hoffmann et
  al.). With the batch fixed, 20 bytes per parameter gives the smallest model only 141
  optimiser steps, so it is short of steps as much as of parameters; real studies scale
  the batch and learning rate with the model. Read the fit as a description of this
  recipe, and E = 1.24 as a fitted constant rather than the entropy of the text: five
  points leave it poorly determined.
- **The largest model sees the training text 1.9 times**, the others less than once; no
  model overfit: every run ended within 0.002 bits/byte of its best evaluation.

## Tokenisation

`decoder.tokenizer` is byte-level BPE written from scratch: text is split into words with
a GPT-2-style pattern, and the most frequent adjacent pair is merged until the vocabulary
is full (incremental pair counts and a heap, fast enough for enwik8's 90 MB; the tests
check the merges against a slow reference). Encoding applies the
merges in the order they were learned; decoding is exact for any bytes.

```bash
python -m decoder.tokenizer train --text data/enwik8 --vocab-size 4096 --out bpe-4096.json
python -m decoder.train pretrain --text data/enwik8 --out runs/bpe --tokenizer bpe-4096.json
```

The tokenizer trains on the training part of the text only. `decoder.train --tokenizer`
still reports bits per *byte*, the summed loss over the bytes its target tokens cover, on
the same held-out text, so models with different vocabularies compare directly.

`scripts/tokenizer_experiment.py` trains the 3.8M model of the scaling study for the same
4,584 steps of 64 × 256 tokens, with bytes and with BPE vocabularies of 512 to 4,096.

| vocabulary | parameters | bytes per token | context in bytes | text seen (epochs) | bits/byte |
|---:|---:|---:|---:|---:|---:|
| bytes | 3,754,752 | 1.00 | 256 | 75M (0.83) | 1.673 |
| 512 | 3,820,288 | 1.84 | 470 | 138M (1.53) | 1.530 |
| 1,024 | 3,951,360 | 2.23 | 570 | 167M (1.86) | 1.491 |
| 2,048 | 4,213,504 | 2.57 | 657 | 193M (2.14) | 1.470 |
| 4,096 | 4,737,792 | 2.89 | 741 | 217M (2.42) | 1.438 |

(The byte row is the scaling study's 3.8M run, to the last digit.)

- **Every vocabulary beats bytes, and larger ones more**, though with diminishing returns:
  the first 256 merges bring 0.14 bits/byte, and doubling from 2,048 to 4,096 tokens
  0.03. The longest tokens are ` which` at 512 and ` International` at 4,096.
- **Most of the gain is more text per step.** The same windows hold 2.9 times as many bytes
  at 4,096 tokens, so the model sees more text and a longer context for nearly the same
  cost per step: the larger output layer makes a step 13% slower (201 s against 178 s for
  the whole run). The 2,048-token model sees as much text as the 9.5M byte model of the
  scaling study (193M against 191M bytes) and nearly matches it (1.470 against 1.467) with
  6.5 times less compute (6 · non-embedding parameters · tokens).
- **The comparison is at equal steps, not equal parameters**: the embedding grows with the
  vocabulary, by a million parameters at 4,096. They are the token lookup and, tied to it, the output
  layer; the transformer in between is the same.

## How MLX differs from PyTorch, and why it matters on unified memory

- **One memory, no devices.** On Apple silicon, CPU and GPU share the same physical memory.
  MLX arrays have no device: the device is chosen per operation, and the same array can feed
  a CPU operation and then a GPU one with no copy. PyTorch code moves tensors with
  `.to(device)`, which on a discrete GPU copies over PCIe and, on a Mac with the MPS
  backend, still goes through a separate allocation. Data loading, tokenisation and
  sampling can stay on the CPU in MLX without transfers, and a model can use most of the
  machine's RAM instead of a separate, smaller GPU memory, which decides how large a model
  a laptop can run.
- **Lazy evaluation.** Operations build a graph; nothing runs until a result is needed or
  `mx.eval` is called. This lets MLX schedule and fuse work and skip what is never used,
  but it changes how code is written and measured: benchmarks must evaluate inside the timed
  region, training loops must evaluate parameters and optimiser state every step or the
  graph keeps growing, and errors surface at evaluation rather than at the line that
  caused them.
- **Function transformations instead of a tape.** `mx.grad` and `nn.value_and_grad` return
  functions that compute gradients; there is no `.grad` attribute and no `zero_grad`.
  Parameters, gradients and optimiser state are nested dictionaries of the same shape.
- **Immutable arrays.** An update creates a new array (MLX reuses the memory when it can), so
  snapshots need no copy; `KVCache` slice assignment records an update rather than
  writing into a buffer.
- **Explicit randomness.** Random functions take PRNG keys, so results do not depend on the
  order of calls. The global generator used by `nn.Dropout` cannot be saved, so the
  training loop reseeds it from (seed, step) to make resume exact.
- **Compilation.** `mx.compile` fuses element-wise operations; it recompiles for every new
  input shape, and arrays reached through a closure are frozen as constants unless they are
  passed as `inputs`, for example `inputs=model.state`. Arrays the function replaces must be
  listed in `outputs`, or the replacement is lost: the compiled decoding step declares the
  KV cache in both.

## Data

- Tiny Shakespeare (`karpathy/char-rnn`, commit `6f9487a6`), the text is public domain;
  sha256 `86c4e6aa…65ed`.
- *Alice's Adventures in Wonderland*, Project Gutenberg eBook #11 (public domain in the
  US); the Gutenberg licence header and footer are stripped before use; sha256 of the
  downloaded file `01b38ea4…725e`.
- enwik8, the first 10^8 bytes of an English Wikipedia dump (Hutter Prize), from
  http://mattmahoney.net/dc/enwik8.zip; Wikipedia text under its licence (CC BY-SA /
  GFDL); sha256 of the unzipped file `2b49720e…24a8`.

## Reproducing

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,mlx]"
ruff check . && ruff format --check . && mypy && pytest

python -m decoder.train pretrain --text data/shakespeare.txt --out runs/pretrain --steps 1000 \
    --deterministic
python scripts/benchmark_generation.py runs/pretrain/model.pt
python scripts/finetune_experiment.py data runs

python scripts/mlx_equivalence.py
python scripts/mlx_equivalence.py --checkpoint runs/pretrain/model.pt --text data/shakespeare.txt
python scripts/compare_training.py --text data/shakespeare.txt --out runs/compare
decoder-benchmark --out benchmark.json --markdown benchmark.md
decoder-benchmark --out benchmark-cpu.json --markdown benchmark-cpu.md --torch-device cpu
decoder-convert torch-to-mlx runs/pretrain/model.pt runs/pretrain/model.safetensors
python scripts/mlx_quantization.py runs/pretrain/model.safetensors data/shakespeare.txt

python -m decoder.train pretrain --text data/shakespeare.txt --out runs/draft-0.8m --steps 1000 \
    --deterministic --config '{"d_model": 128, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2, "d_ff": 384}'
python -m decoder.train pretrain --text data/shakespeare.txt --out runs/draft-0.1m --steps 1000 \
    --deterministic --config '{"d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1, "d_ff": 192}'
python scripts/speculative_decoding.py runs/pretrain/model.pt runs/draft-0.8m/model.pt \
    data/shakespeare.txt --device cuda > speculative-0.8m-cuda.json
python scripts/speculative_decoding.py runs/pretrain/model.pt runs/draft-0.8m/model.pt \
    data/shakespeare.txt --device cpu --threads 8 > speculative-0.8m-cpu.json
```

(and the same two for `runs/draft-0.1m`).

```bash
python scripts/scaling_study.py run data/enwik8 runs/scaling
python scripts/scaling_study.py fit runs/scaling > scaling.json
python scripts/tokenizer_experiment.py run data/enwik8 runs/tokenizers
python scripts/tokenizer_experiment.py report runs/tokenizers > tokenizers.json
```

## Licence

MIT.
