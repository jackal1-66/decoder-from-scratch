"""What float16 and 8- and 4-bit quantisation cost a trained MLX model.

    decoder-convert torch-to-mlx runs/pretrain/model.pt runs/pretrain/model.safetensors
    python scripts/mlx_quantization.py runs/pretrain/model.safetensors data/shakespeare.txt

Each variant is made from the float32 model: float16 casts every weight;
``nn.quantize`` stores the weights of every linear layer and of the embedding (and with
it the tied output head) as ``bits``-bit integers with a float scale and offset per group
of ``group_size`` consecutive weights. Activations stay in float32 (float16 for the
float16 variant). Reported per variant: weight bytes, bits per byte on the validation
split used in training (the last 10% of the text), the largest logit change against
float32 on those windows, the first position where greedy generation leaves the float32
tokens, and the median forward-pass time. Prints JSON.
"""

import argparse
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from decoder.train import eval_batches, load_bytes, split
from decoder_mlx.checkpoint import load_model
from decoder_mlx.model import Decoder, flat_parameters
from decoder_mlx.sampling import generate
from decoder_mlx.train import evaluate


def variant(path: Path, name: str, group_size: int) -> Decoder:
    model = load_model(path)
    model.eval()
    if name == "float16":
        model.set_dtype(mx.float16)
    elif name != "float32":
        nn.quantize(model, group_size=group_size, bits=int(name.removeprefix("int")))
    return model


def weight_bytes(model: Decoder) -> int:
    return sum(a.nbytes for a in flat_parameters(model.parameters()).values())


def first_difference(tokens: mx.array, reference: mx.array) -> int | None:
    """First generated position where any row differs from the reference, or None."""
    differs = np.flatnonzero((np.array(tokens) != np.array(reference)).any(axis=0))
    return int(differs[0]) if differs.size else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="MLX model.safetensors")
    p.add_argument("text", type=Path, help="the pretraining text (validation: its last 10%%)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    val = split(load_bytes(args.text), 0.1)[1]
    config = load_model(args.checkpoint).config
    T = config.max_seq_len
    x, _ = next(eval_batches(val, T, max_windows=8, batch_size=8))
    windows = mx.array(x.numpy().astype(np.int32))
    prompt = windows[:, : T - args.new_tokens]

    reference = variant(args.checkpoint, "float32", args.group_size)
    reference_logits = reference(windows)
    reference_tokens = generate(reference, prompt, args.new_tokens, 0.0)[:, prompt.shape[1] :]
    rows = []
    for name in ("float32", "float16", "int8", "int4"):
        model = variant(args.checkpoint, name, args.group_size)
        logits = model(windows).astype(mx.float32)
        tokens = generate(model, prompt, args.new_tokens, 0.0)[:, prompt.shape[1] :]
        mx.eval(model(windows))  # warm-up
        seconds = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            mx.eval(model(windows))
            seconds.append(time.perf_counter() - start)
        rows.append({
            "variant": name,
            "weight_bytes": weight_bytes(model),
            "val_bpb": evaluate(model, val, T),
            "max_abs_logit_change": float(np.array(mx.abs(logits - reference_logits).max())),
            "greedy_first_difference": first_difference(tokens, reference_tokens),
            "forward_median_s": statistics.median(seconds),
        })  # fmt: skip

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "parameters": reference.num_parameters(),
        "group_size": args.group_size,
        "windows": f"8 x {T} validation tokens; greedy: {args.new_tokens} new tokens after "
        f"{prompt.shape[1]}",
        "versions": {"mlx": version("mlx"), "numpy": np.__version__},
        "machine": platform.machine(),
        "mlx_device": str(mx.default_device()),
        "max_abs_logit": float(np.array(mx.abs(reference_logits).max())),
        "variants": rows,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
