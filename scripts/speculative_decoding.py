"""Speculative decoding with trained models: acceptance rate and speed against plain decoding.

    python scripts/speculative_decoding.py runs/pretrain/model.pt runs/draft/model.pt \\
        data/shakespeare.txt [--device cuda] > speculative.json

One sequence at a time (batch 1, the setting speculative decoding is for), on
``--prompts`` prompts taken from the validation text (its last 10%), each continued by
``--new-tokens`` bytes. For each temperature, plain cached decoding with the target is the
baseline; speculative decoding runs with each number of draft tokens k. Times are the
median over the prompts of the median of ``--repeats`` runs, after one warm-up run.
On a CPU, ``--threads`` fixes the number of threads: with models this small, more threads
make a step slower rather than faster, and the timings follow the machine's other load.
Greedy speculative output is checked to equal the baseline's, token for token.

Prints JSON: per (temperature, k) the acceptance rate, tokens per target pass, time and
speed-up, plus the cost of one decoding step of each model alone, which bounds the
possible speed-up.
"""

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch

from decoder.model import Config, Decoder, KVCache
from decoder.sampling import generate
from decoder.speculative import speculative_generate
from decoder.train import load_bytes, split


def load(path: Path, device: str) -> Decoder:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Decoder(Config(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def timed(fn: Callable[[], Any], device: str, repeats: int) -> tuple[float, Any]:
    """Median seconds of ``repeats`` calls after a warm-up call, and the last result."""
    result = fn()
    seconds = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds), result


@torch.no_grad()
def step_seconds(model: Decoder, prompt: torch.Tensor, device: str, repeats: int) -> float:
    """Time of one cached decoding step (one token) after the prompt."""
    cache = KVCache(model.config, 1, torch.device(device), model.embed.weight.dtype)
    model(prompt, cache=cache)
    token = prompt[:, -1:]
    n = 50
    seconds, _ = timed(
        lambda: [model(token, start=prompt.shape[1], cache=cache) for _ in range(n)],
        device,
        repeats,
    )
    return seconds / n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("target", type=Path, help="model.pt of the model to generate from")
    p.add_argument("draft", type=Path, help="model.pt of the (smaller) draft model")
    p.add_argument("text", type=Path, help="the pretraining text (prompts: its last 10%%)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--prompt-length", type=int, default=56)
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--draft-tokens", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.8])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, help="CPU threads (default: PyTorch's choice)")
    args = p.parse_args()
    device = args.device
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    target, draft = load(args.target, device), load(args.draft, device)
    val = split(load_bytes(args.text), 0.1)[1]
    stride = (len(val) - args.prompt_length) // args.prompts
    prompts = [val[i * stride : i * stride + args.prompt_length][None].to(device)
               for i in range(args.prompts)]  # fmt: skip

    def plain(prompt: torch.Tensor, temperature: float) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(0)
        return generate(target, prompt, args.new_tokens, temperature, generator=gen)

    def speculative(prompt: torch.Tensor, temperature: float, k: int) -> Any:
        gen = torch.Generator(device=device).manual_seed(0)
        return speculative_generate(target, draft, prompt, args.new_tokens, k, temperature,
                                    generator=gen)  # fmt: skip

    rows = []
    for temperature in args.temperatures:
        baseline, expected = [], []
        for prompt in prompts:
            seconds, tokens = timed(partial(plain, prompt, temperature), device, args.repeats)
            baseline.append(seconds)
            expected.append(tokens)
        baseline_seconds = statistics.median(baseline)
        rows.append({"temperature": temperature, "draft_tokens": 0, "seconds": baseline_seconds})
        for k in args.draft_tokens:
            times, rounds, accepted, drafted = [], 0, 0, 0
            for prompt, reference in zip(prompts, expected, strict=True):
                run = partial(speculative, prompt, temperature, k)
                seconds, (tokens, stats) = timed(run, device, args.repeats)
                if temperature == 0.0 and not torch.equal(tokens, reference):
                    raise AssertionError(f"k={k}: greedy speculative output differs")
                times.append(seconds)
                rounds += stats.rounds
                accepted += stats.accepted
                drafted += stats.drafted
            rows.append({
                "temperature": temperature,
                "draft_tokens": k,
                "acceptance_rate": accepted / drafted,
                "tokens_per_target_pass": (accepted + rounds) / rounds,
                "seconds": statistics.median(times),
                "speedup": baseline_seconds / statistics.median(times),
            })  # fmt: skip
            print(json.dumps(rows[-1]), flush=True, file=sys.stderr)  # progress

    report = {
        "target": str(args.target),
        "draft": str(args.draft),
        "target_parameters": target.num_parameters(),
        "draft_parameters": draft.num_parameters(),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "settings": {k: v for k, v in vars(args).items() if k not in ("target", "draft", "text")},
        "step_seconds": {
            "target": step_seconds(target, prompts[0], device, args.repeats),
            "draft": step_seconds(draft, prompts[0], device, args.repeats),
        },
        "results": rows,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
