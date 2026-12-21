"""Bytes against BPE tokens: the same model and training budget, different vocabularies.

    python scripts/tokenizer_experiment.py run data/enwik8 runs/tokenizers
    python scripts/tokenizer_experiment.py run data/enwik8 runs/tokenizers --vocab-sizes 1024
    python scripts/tokenizer_experiment.py report runs/tokenizers > tokenizers.json

For each vocabulary size a BPE tokenizer is trained on the training part of the text
(``python -m decoder.tokenizer train``); 256 means plain bytes, no tokenizer. Every model
has the 3.8M-parameter shape of ``scripts/scaling_study.py`` (the embedding, which is
also the output layer, grows with the vocabulary) and the same number of steps of 64
windows of 256 tokens, so each step costs about the same; a larger vocabulary puts more
bytes into each window, so the model sees more text and a longer context in bytes, and
pays for a larger output layer. Held-out bits per byte are measured on the same 512 KB.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from decoder.tokenizer import Tokenizer

SHAPE = {"d_model": 256, "n_layers": 5, "n_heads": 4, "n_kv_heads": 2, "d_ff": 704}
STEPS, WARMUP, EVAL_EVERY, EVAL_WINDOWS = 4584, 100, 573, 2000
VOCAB_SIZES = [256, 512, 1024, 2048, 4096]


def run(text: Path, out: Path, vocab_sizes: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for size in vocab_sizes:
        command = [sys.executable, "-m", "decoder.train", "pretrain", "--text", str(text),
                   "--out", str(out / f"vocab-{size}"), "--config", json.dumps(SHAPE),
                   "--dropout", "0", "--deterministic", "--steps", str(STEPS),
                   "--warmup-steps", str(WARMUP), "--eval-every", str(EVAL_EVERY),
                   "--eval-windows", str(EVAL_WINDOWS)]  # fmt: skip
        if size != 256:
            tokenizer = out / f"bpe-{size}.json"
            subprocess.run([sys.executable, "-m", "decoder.tokenizer", "train", "--text",
                            str(text), "--vocab-size", str(size), "--out", str(tokenizer)],
                           check=True)  # fmt: skip
            command += ["--tokenizer", str(tokenizer)]
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)


def report(out: Path) -> dict[str, Any]:
    rows = []
    for size in VOCAB_SIZES:
        run_dir = out / f"vocab-{size}"
        if not (run_dir / "summary.json").exists():
            continue
        summary = json.loads((run_dir / "summary.json").read_text())
        log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
        evals = [r for r in log if "val_bpb" in r]
        tokenizer = summary["tokenizer"]
        train_tokens = tokenizer["train_tokens"] if tokenizer else summary["train_bytes"]
        bytes_per_token = summary["train_bytes"] / train_tokens
        seen_tokens = STEPS * 64 * summary["model_config"]["max_seq_len"]
        row = {
            "vocab_size": size,
            "parameters": summary["parameters"],
            "bytes_per_token": bytes_per_token,
            "context_bytes": bytes_per_token * summary["model_config"]["max_seq_len"],
            "train_bytes_seen": seen_tokens * bytes_per_token,
            "epochs": seen_tokens / train_tokens,
            "val_bpb": summary["final_bpb"]["val"],
            "seconds": evals[-1]["seconds"],
            "curve": [(r["step"], r["val_bpb"]) for r in evals],
        }
        if tokenizer:
            merges = Tokenizer.load(Path(tokenizer["path"]))
            row["longest_tokens"] = sorted((t.decode("utf-8", "replace") for t in merges.vocab),
                                           key=len)[-5:]  # fmt: skip
        rows.append(row)
    return {"shape": SHAPE, "steps": STEPS, "eval_windows": EVAL_WINDOWS, "results": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="train the tokenizers and models")
    r.add_argument("text", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--vocab-sizes", type=int, nargs="+", choices=VOCAB_SIZES, default=VOCAB_SIZES)
    f = commands.add_parser("report", help="collect finished runs; print JSON")
    f.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "run":
        run(args.text, args.out, args.vocab_sizes)
    else:
        print(json.dumps(report(args.out), indent=2))


if __name__ == "__main__":
    main()
