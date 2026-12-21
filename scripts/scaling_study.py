"""A small scaling study: held-out bits per byte against model size, at 20 tokens per parameter.

    python scripts/scaling_study.py run data/enwik8 runs/scaling     # train every size
    python scripts/scaling_study.py run data/enwik8 runs/scaling --sizes 1.1M
    python scripts/scaling_study.py fit runs/scaling > scaling.json  # fit, print table

Five models from 0.1M to 9.5M parameters, the same shape family (RoPE, GQA, SwiGLU; head
size 32-64; feed-forward about 2.7 x d_model). Each is trained on 20 tokens (bytes) per
parameter, the compute-optimal ratio of Hoffmann et al. (2022, "Chinchilla"), with the
recipe of ``decoder.train``: AdamW, learning rate 1e-3, warm-up over 10% of the steps (at
most 100), cosine decay; no dropout, because no model sees the data more than about
twice; ``--deterministic``. Validation is 2,000 windows (512 KB) of the held-out last 10%.

``fit`` fits L(N) = E + A / N^alpha to the final validation bits per byte, with N the
parameters without the embedding (Kaplan et al., 2020), by least squares in L: for each E
on a fine grid below the smallest loss, log(L - E) is linear in log N.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from decoder.config import Config
from decoder.train import TrainConfig

SIZES = {  # name: (d_model, n_layers, n_heads, n_kv_heads, d_ff)
    "0.1M": (64, 2, 2, 1, 192),
    "0.3M": (96, 3, 3, 1, 256),
    "1.1M": (160, 4, 5, 1, 416),
    "3.8M": (256, 5, 4, 2, 704),
    "9.5M": (384, 6, 6, 2, 1024),
}
TOKENS_PER_PARAMETER = 20
EVAL_WINDOWS = 2000


def config(name: str) -> Config:
    d, layers, heads, kv_heads, d_ff = SIZES[name]
    return Config(d_model=d, n_layers=layers, n_heads=heads, n_kv_heads=kv_heads, d_ff=d_ff)


def parameters(c: Config) -> tuple[int, int]:
    """All parameters and those outside the (tied) embedding, counted from the shapes."""
    kv = c.n_kv_heads * c.head_dim
    per_layer = 2 * c.d_model * c.d_model + 2 * c.d_model * kv + 3 * c.d_model * c.d_ff
    per_layer += 2 * c.d_model  # the two RMSNorm gains
    non_embedding = c.n_layers * per_layer + c.d_model  # + final norm
    return non_embedding + c.vocab_size * c.d_model, non_embedding


def plan(name: str) -> dict[str, int]:
    c = config(name)
    total, _ = parameters(c)
    tokens_per_step = TrainConfig.batch_size * c.max_seq_len
    steps = math.ceil(TOKENS_PER_PARAMETER * total / tokens_per_step)
    return {"steps": steps, "warmup_steps": min(100, max(1, steps // 10)),
            "eval_every": max(1, steps // 8)}  # fmt: skip


def run(text: Path, out: Path, names: list[str]) -> None:
    for name in names:
        c, p = config(name), plan(name)
        overrides = {f: getattr(c, f) for f in ("d_model", "n_layers", "n_heads", "n_kv_heads",
                                                 "d_ff")}  # fmt: skip
        command = [sys.executable, "-m", "decoder.train", "pretrain", "--text", str(text),
                   "--out", str(out / name), "--config", json.dumps(overrides),
                   "--dropout", "0", "--deterministic", "--eval-windows", str(EVAL_WINDOWS),
                   "--steps", str(p["steps"]), "--warmup-steps", str(p["warmup_steps"]),
                   "--eval-every", str(p["eval_every"])]  # fmt: skip
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)


def fit_power_law(n: list[float], loss: list[float]) -> dict[str, float]:
    """L = E + A / N^alpha, least squares in L over a grid of E."""
    best: dict[str, float] = {}
    lowest = min(loss)
    for i in range(1, 2000):
        e = lowest * i / 2000
        xs = [math.log(v) for v in n]
        ys = [math.log(v - e) for v in loss]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
            (x - mx) ** 2 for x in xs
        )
        a = math.exp(my - slope * mx)
        sse = sum((e + a * v**slope - y) ** 2 for v, y in zip(n, loss, strict=True))
        if not best or sse < best["sse"]:
            best = {"E": e, "A": a, "alpha": -slope, "sse": sse}
    best["rmse"] = math.sqrt(best.pop("sse") / len(loss))
    return best


def fit(out: Path) -> dict[str, Any]:
    rows = []
    for name in SIZES:
        summary_path = out / name / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        log = [json.loads(line) for line in (out / name / "log.jsonl").read_text().splitlines()]
        evals = [r for r in log if "val_bpb" in r]
        total, non_embedding = parameters(config(name))
        assert summary["parameters"] == total, f"{name}: parameter count differs"
        steps = summary["train_config"]["steps"]
        tokens = steps * TrainConfig.batch_size * config(name).max_seq_len
        rows.append({
            "size": name,
            "parameters": total,
            "non_embedding_parameters": non_embedding,
            "tokens": tokens,
            "flops": 6 * non_embedding * tokens,  # forward + backward, attention excluded
            "val_bpb": summary["final_bpb"]["val"],
            "seconds": evals[-1]["seconds"],
            "curve": [(r["step"], r["val_bpb"]) for r in evals],
        })  # fmt: skip
    if len(rows) < 3:
        raise SystemExit(f"need at least 3 finished sizes in {out}, found {len(rows)}")
    law = fit_power_law([r["non_embedding_parameters"] for r in rows], [r["val_bpb"] for r in rows])
    for r in rows:
        r["fitted_bpb"] = law["E"] + law["A"] * r["non_embedding_parameters"] ** -law["alpha"]
    return {"tokens_per_parameter": TOKENS_PER_PARAMETER, "eval_windows": EVAL_WINDOWS,
            "fit": law, "results": rows}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="train the models")
    r.add_argument("text", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--sizes", nargs="+", choices=list(SIZES), default=list(SIZES))
    f = commands.add_parser("fit", help="fit the power law to finished runs; print JSON")
    f.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "run":
        run(args.text, args.out, args.sizes)
    else:
        print(json.dumps(fit(args.out), indent=2))


if __name__ == "__main__":
    main()
