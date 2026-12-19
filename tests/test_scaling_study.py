"""scripts/scaling_study.py: parameter counts, run plans and the power-law fit."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from decoder.model import Decoder


@pytest.fixture(scope="module")
def study() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "scaling_study.py"
    spec = importlib.util.spec_from_file_location("scaling_study", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["scaling_study"] = module
    spec.loader.exec_module(module)
    return module


def test_parameter_counts_match_the_model(study: ModuleType) -> None:
    for name in study.SIZES:
        config = study.config(name)
        total, non_embedding = study.parameters(config)
        assert total == Decoder(config).num_parameters()
        assert total - non_embedding == config.vocab_size * config.d_model


def test_plans_give_twenty_tokens_per_parameter(study: ModuleType) -> None:
    for name in study.SIZES:
        plan = study.plan(name)
        tokens = plan["steps"] * 64 * 256
        total, _ = study.parameters(study.config(name))
        assert 20 * total <= tokens < 20 * total + 64 * 256
        assert 1 <= plan["warmup_steps"] <= min(100, plan["steps"])


def test_fit_recovers_a_known_power_law(study: ModuleType) -> None:
    n = [1e5, 3e5, 1e6, 3e6, 1e7]
    law = study.fit_power_law(n, [1.2 + 40 * v**-0.25 for v in n])
    assert law["E"] == pytest.approx(1.2, abs=2e-3)
    assert law["alpha"] == pytest.approx(0.25, abs=2e-3)
    assert law["rmse"] < 1e-3


def test_fit_reads_finished_runs(study: ModuleType, tmp_path: Path) -> None:
    for i, name in enumerate(["0.1M", "0.3M", "1.1M"]):
        run = tmp_path / name
        run.mkdir()
        steps = study.plan(name)["steps"]
        total, _ = study.parameters(study.config(name))
        bpb = 3.0 - 0.5 * i
        (run / "summary.json").write_text(json.dumps({
            "parameters": total, "train_config": {"steps": steps}, "final_bpb": {"val": bpb}
        }))  # fmt: skip
        log = [{"step": 0, "seconds": 0.0, "val_bpb": 8.0}, {"step": steps, "train_bpb": 2.0},
               {"step": steps, "seconds": 10.0 + i, "val_bpb": bpb}]  # fmt: skip
        (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    report = study.fit(tmp_path)
    assert [r["size"] for r in report["results"]] == ["0.1M", "0.3M", "1.1M"]
    assert [r["val_bpb"] for r in report["results"]] == [3.0, 2.5, 2.0]
    assert report["results"][1]["seconds"] == 11.0
    assert report["results"][0]["curve"] == [(0, 8.0), (study.plan("0.1M")["steps"], 3.0)]
