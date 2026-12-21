"""scripts/tokenizer_experiment.py: collecting finished runs."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from decoder.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def experiment() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "tokenizer_experiment.py"
    spec = importlib.util.spec_from_file_location("tokenizer_experiment", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["tokenizer_experiment"] = module
    spec.loader.exec_module(module)
    return module


def test_report_reads_byte_and_bpe_runs(experiment: ModuleType, tmp_path: Path) -> None:
    tokenizer = Tokenizer.train(b"the cat sat on the mat " * 50, 300)
    tokenizer.save(tmp_path / "bpe-512.json")
    for size, train_tokens in [(256, None), (512, 400)]:
        run = tmp_path / f"vocab-{size}"
        run.mkdir()
        tok = None
        if train_tokens:
            tok = {"path": str(tmp_path / "bpe-512.json"), "vocab_size": 300,
                   "train_tokens": train_tokens}  # fmt: skip
        (run / "summary.json").write_text(json.dumps({
            "parameters": 1000 + size, "train_bytes": 1000, "tokenizer": tok,
            "model_config": {"max_seq_len": 256}, "final_bpb": {"val": 2.0 - size / 1000},
        }))  # fmt: skip
        final = {"step": experiment.STEPS, "seconds": 5.0, "val_bpb": 2.0 - size / 1000}
        log = [{"step": 0, "seconds": 0.0, "val_bpb": 8.0}, final]
        (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    rows = experiment.report(tmp_path)["results"]
    assert [r["vocab_size"] for r in rows] == [256, 512]
    assert rows[0]["bytes_per_token"] == 1.0 and rows[1]["bytes_per_token"] == 2.5
    assert rows[1]["context_bytes"] == 640.0
    assert rows[1]["epochs"] == experiment.STEPS * 64 * 256 / 400
    assert len(rows[1]["longest_tokens"]) == 5 and "longest_tokens" not in rows[0]
