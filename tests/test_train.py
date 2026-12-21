import json
import os
import sys
from pathlib import Path

import pytest
import torch

import decoder.train as train_module
from decoder.config import config_with
from decoder.lora import apply_lora
from decoder.model import Config, Decoder
from decoder.tokenizer import Tokenizer
from decoder.train import TrainConfig, eval_batches, load_bytes, lr_at, split, train


def test_gutenberg_header_and_footer_are_stripped(tmp_path: Path) -> None:
    raw = (
        "licence text\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nThe book.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nmore licence\n"
    )
    path = tmp_path / "book.txt"
    path.write_text(raw)
    assert bytes(load_bytes(path, gutenberg=True).tolist()) == b"The book.\n"


def test_split_is_contiguous() -> None:
    data = torch.arange(100)
    train, held = split(data, 0.2)
    assert train.tolist() == list(range(80)) and held.tolist() == list(range(80, 100))


def test_schedule_warms_up_then_decays_to_floor() -> None:
    cfg = TrainConfig(steps=1000, warmup_steps=100, learning_rate=1.0, min_lr_fraction=0.1)
    assert lr_at(0, cfg) == 0.01
    assert lr_at(99, cfg) == 1.0
    assert abs(lr_at(1000, cfg) - 0.1) < 1e-9


def test_training_learns_a_repetitive_text_on_cpu(tmp_path: Path) -> None:
    data = torch.tensor(list(b"abcdefgh" * 400), dtype=torch.long)
    train_data, val = split(data, 0.1)
    config = Config(d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=32)
    model = Decoder(config)
    cfg = TrainConfig(steps=150, batch_size=8, learning_rate=3e-3, warmup_steps=10, eval_every=50)
    final = train(model, train_data, {"val": val}, cfg, tmp_path, device="cpu")
    assert final["val"] < 0.5  # 8 equiprobable bytes would be 3 bits; the pattern is ~0
    records = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if "val_bpb" in r] == [0, 50, 100, 150]
    assert [r["step"] for r in records if "train_bpb" in r] == [0, 50, 100]


@pytest.mark.parametrize("grad_accum", [0, 3])
def test_grad_accum_must_divide_the_batch(grad_accum: int) -> None:
    with pytest.raises(ValueError, match="grad_accum"):
        TrainConfig(batch_size=8, grad_accum=grad_accum)


def test_gradient_accumulation_gives_the_full_batch_update(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    train_data, val = split(torch.randint(0, 256, (4_000,), generator=generator), 0.1)
    config = Config(d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=32)
    torch.manual_seed(0)
    initial = Decoder(config).state_dict()
    curves, finals = [], []
    for grad_accum in (1, 4):
        model = Decoder(config)
        model.load_state_dict(initial)
        cfg = TrainConfig(steps=20, batch_size=8, warmup_steps=5, eval_every=10, log_every=1,
                          grad_accum=grad_accum)  # fmt: skip
        out = tmp_path / str(grad_accum)
        finals.append(train(model, train_data, {"val": val}, cfg, out, device="cpu")["val"])
        lines = (out / "log.jsonl").read_text().splitlines()
        curves.append([r["train_bpb"] for r in map(json.loads, lines) if "train_bpb" in r])
    assert len(curves[0]) == 20
    assert curves[1] == pytest.approx(curves[0], rel=1e-5)
    assert finals[1] == pytest.approx(finals[0], rel=1e-5)


def test_lora_finetune_leaves_base_weights_untouched(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = Config(d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=32)
    model = Decoder(config)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    apply_lora(model, targets=("wq", "wv"), rank=2)
    data = torch.tensor(list(b"xyz" * 300), dtype=torch.long)
    train(model, data, {}, TrainConfig(steps=20, batch_size=4, warmup_steps=2, eval_every=100),
          tmp_path, device="cpu")  # fmt: skip
    state = model.state_dict()
    for name, value in base.items():
        lora_name = name.replace(".wq.", ".wq.base.").replace(".wv.", ".wv.base.")
        torch.testing.assert_close(state[lora_name], value)


def test_eval_batches_are_consecutive_non_overlapping_windows() -> None:
    data = torch.arange(100)
    batches = list(eval_batches(data, seq_len=10, max_windows=5, batch_size=2))
    assert [x.shape[0] for x, _ in batches] == [2, 2, 1]
    x = torch.cat([x for x, _ in batches])
    y = torch.cat([y for _, y in batches])
    assert x[:, 0].tolist() == [0, 10, 20, 30, 40]
    assert torch.equal(y, x + 1)


def test_main_seeds_the_initial_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = tmp_path / "text.txt"
    text.write_bytes(b"to be or not to be " * 100)
    initial: list[dict[str, torch.Tensor]] = []

    def record_initial_weights(model: Decoder, *args: object, **kwargs: object) -> dict[str, float]:
        initial.append({k: v.clone() for k, v in model.state_dict().items()})
        out = args[3]
        assert isinstance(out, Path)
        out.mkdir(parents=True)
        return {}

    monkeypatch.setattr(train_module, "train", record_initial_weights)
    for run, seed in enumerate([0, 0, 1]):
        torch.manual_seed(100 + run)  # whatever ran before main() must not matter
        argv = ["decoder.train", "pretrain", "--text", str(text), "--seed", str(seed),
                "--out", str(tmp_path / f"run{run}")]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        train_module.main()
    same_seed, other_seed = initial[1], initial[2]
    for name, value in initial[0].items():
        torch.testing.assert_close(same_seed[name], value, rtol=0, atol=0)
    assert not torch.equal(other_seed["embed.weight"], initial[0]["embed.weight"])


def test_deterministic_flag_selects_deterministic_kernels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = tmp_path / "text.txt"
    text.write_bytes(b"to be or not to be " * 100)
    calls: list[bool] = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", calls.append)
    monkeypatch.setattr(train_module, "train", lambda *args, **kwargs: {})
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    for run, flags in enumerate([[], ["--deterministic"]]):
        out = tmp_path / f"run{run}"
        out.mkdir()  # train() would create it
        argv = ["decoder.train", "pretrain", "--text", str(text), "--out", str(out), *flags]
        monkeypatch.setattr(sys, "argv", argv)
        train_module.main()
        summary = json.loads((out / "summary.json").read_text())
        assert summary["deterministic"] == bool(flags)
    assert calls == [True]
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_config_with_changes_the_given_fields() -> None:
    config = config_with('{"d_model": 192, "n_layers": 4}', dropout=0.1)
    assert (config.d_model, config.n_layers, config.dropout) == (192, 4, 0.1)
    assert config.n_heads == Config().n_heads
    for text, message in [("[1]", "JSON object"), ("{", "not JSON"),
                          ('{"layers": 4}', "unknown Config fields"),
                          ('{"dropout": 0.0}', "own options"),
                          ('{"d_model": 100}', "divisible")]:  # fmt: skip
        with pytest.raises(ValueError, match=message):
            config_with(text, dropout=0.1)


def test_pretrain_builds_the_model_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = tmp_path / "text.txt"
    text.write_bytes(b"to be or not to be " * 100)
    monkeypatch.setattr(train_module, "train", lambda *args, **kwargs: {})
    (tmp_path / "run").mkdir()  # train() would create it
    argv = ["decoder.train", "pretrain", "--text", str(text), "--out", str(tmp_path / "run"),
            "--config", '{"d_model": 96, "n_layers": 2}']  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    train_module.main()
    checkpoint = torch.load(tmp_path / "run" / "model.pt", weights_only=True)
    assert checkpoint["config"]["d_model"] == 96 and checkpoint["config"]["n_layers"] == 2
    assert checkpoint["model"]["embed.weight"].shape == (256, 96)
    monkeypatch.setattr(sys, "argv", [*argv[:2], "--config", "{bad", *argv[2:6]])
    with pytest.raises(SystemExit):
        train_module.main()


def test_training_options_reach_the_train_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = tmp_path / "text.txt"
    text.write_bytes(b"to be or not to be " * 100)
    configs: list[TrainConfig] = []

    def record(model: Decoder, data: object, evals: object, cfg: TrainConfig, out: Path,
               *args: object, **kwargs: object) -> dict[str, float]:  # fmt: skip
        configs.append(cfg)
        out.mkdir(parents=True)
        return {}

    monkeypatch.setattr(train_module, "train", record)
    argv = ["decoder.train", "pretrain", "--text", str(text), "--out", str(tmp_path / "run"),
            "--warmup-steps", "7", "--eval-every", "9", "--eval-windows", "11"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    train_module.main()
    assert (configs[0].warmup_steps, configs[0].eval_every, configs[0].eval_windows) == (7, 9, 11)
    monkeypatch.setattr(sys, "argv", [*argv[:-2], "--eval-windows", "0"])
    with pytest.raises(SystemExit):
        train_module.main()


def test_load_bytes_gives_the_utf8_bytes(tmp_path: Path) -> None:
    path = tmp_path / "text.txt"
    path.write_text("Ünïcödé text\n", encoding="utf-8")
    assert load_bytes(path).tolist() == list("Ünïcödé text\n".encode())


def test_bits_per_byte_count_the_bytes_of_each_target_token() -> None:
    torch.manual_seed(0)
    config = Config(vocab_size=20, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64,
                    max_seq_len=8)  # fmt: skip
    model = Decoder(config)
    data = torch.randint(0, 20, (100,))
    per_token = train_module.evaluate(model, data, 8, "cpu")
    ones = train_module.evaluate(
        model, data, 8, "cpu", token_bytes=torch.ones(20, dtype=torch.long)
    )
    assert ones == per_token
    lengths = torch.arange(20) % 3 + 1  # tokens of 1, 2 or 3 bytes
    targets = torch.cat([y.flatten() for _, y in eval_batches(data, 8)])
    per_byte = train_module.evaluate(model, data, 8, "cpu", token_bytes=lengths)
    assert per_byte == pytest.approx(per_token * len(targets) / int(lengths[targets].sum()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bits_per_byte_on_the_gpu() -> None:
    torch.manual_seed(0)
    config = Config(vocab_size=20, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64,
                    max_seq_len=8)  # fmt: skip
    model = Decoder(config)
    data = torch.randint(0, 20, (100,))
    lengths = torch.arange(20) % 3 + 1
    on_cpu = train_module.evaluate(model, data, 8, "cpu", token_bytes=lengths)
    on_gpu = train_module.evaluate(model.cuda(), data, 8, "cuda", token_bytes=lengths)
    assert on_gpu == pytest.approx(on_cpu, rel=1e-2)  # float16 autocast on the GPU


def test_pretrain_with_a_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = ("The quick brown fox jumps over the lazy dog. " * 40 + "Zebras graze. " * 40).encode()
    text = tmp_path / "text.txt"
    text.write_bytes(raw)
    tokenizer = Tokenizer.train(raw[: int(len(raw) * 0.9)], 300)
    tokenizer.save(tmp_path / "bpe.json")
    seen: dict[str, object] = {}

    def record(model: Decoder, data: torch.Tensor, evals: dict[str, torch.Tensor],
               cfg: TrainConfig, out: Path, **kwargs: object) -> dict[str, float]:  # fmt: skip
        seen.update(model=model, data=data, evals=evals, **kwargs)
        out.mkdir(parents=True)
        return {"val": 1.0}

    monkeypatch.setattr(train_module, "train", record)
    argv = ["decoder.train", "pretrain", "--text", str(text), "--out", str(tmp_path / "run"),
            "--tokenizer", str(tmp_path / "bpe.json"), "--config", '{"max_seq_len": 16}',
            "--eval-windows", "3"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    train_module.main()
    cut = int(len(raw) * 0.9)
    model, data, evals = seen["model"], seen["data"], seen["evals"]
    assert isinstance(model, Decoder) and model.config.vocab_size == tokenizer.vocab_size
    assert isinstance(data, torch.Tensor) and isinstance(evals, dict)
    assert tokenizer.decode(data.tolist()) == raw[:cut]
    assert tokenizer.decode(evals["val"].tolist()) == raw[cut : cut + 3 * 16]
    assert seen["token_bytes"].tolist() == [len(t) for t in tokenizer.vocab]  # type: ignore[attr-defined]
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["train_bytes"] == cut
    assert summary["tokenizer"]["vocab_size"] == tokenizer.vocab_size
    assert Tokenizer.load(tmp_path / "run" / "tokenizer.json").merges == tokenizer.merges
    monkeypatch.setattr(sys, "argv", [*argv[:-4], "--config", '{"vocab_size": 512}'])
    with pytest.raises(SystemExit):  # the vocabulary comes from the tokenizer
        train_module.main()
