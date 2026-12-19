import pytest
import torch

from decoder.model import Config, Decoder
from decoder.sampling import filter_logits, generate, left_pad, sample_next


def test_greedy_is_argmax() -> None:
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 2.9]])
    assert sample_next(logits, temperature=0.0).tolist() == [1, 0]
    assert sample_next(logits, top_k=1).tolist() == [1, 0]


def test_top_k_keeps_k_largest() -> None:
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    kept = torch.isfinite(filter_logits(logits, top_k=2))
    assert kept.tolist() == [[False, True, True, False]]


def test_top_p_keeps_smallest_nucleus() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()

    def kept(p: float) -> list[list[bool]]:
        return torch.isfinite(filter_logits(logits, top_p=p)).tolist()

    assert kept(0.5) == [[True, False, False, False]]
    assert kept(0.7) == [[True, True, False, False]]
    assert kept(0.9) == [[True, True, True, False]]
    assert kept(1e-9) == [[True, False, False, False]]  # the top token always survives


def test_sampling_follows_the_distribution() -> None:
    probs = torch.tensor([0.6, 0.3, 0.1])
    gen = torch.Generator().manual_seed(0)
    draws = sample_next(probs.log().expand(20_000, 3), generator=gen)
    freq = torch.bincount(draws, minlength=3).float() / 20_000
    torch.testing.assert_close(freq, probs, atol=0.015, rtol=0)


def test_low_temperature_concentrates_on_the_mode() -> None:
    logits = torch.tensor([1.0, 0.5, 0.0]).expand(5_000, 3)
    gen = torch.Generator().manual_seed(0)
    cold = sample_next(logits, temperature=0.1, generator=gen)
    hot = sample_next(logits, temperature=10.0, generator=gen)
    assert (cold == 0).float().mean() > 0.99
    assert (hot == 0).float().mean() < 0.4


def test_cached_and_uncached_generation_agree(model: Decoder, config: Config) -> None:
    prompt = torch.randint(0, config.vocab_size, (2, 5))
    with_cache = generate(model, prompt, max_new_tokens=20, temperature=0.0)
    without = generate(model, prompt, max_new_tokens=20, temperature=0.0, use_cache=False)
    assert torch.equal(with_cache, without)
    assert torch.equal(with_cache[:, :5], prompt)


def test_compiled_generation_gives_the_eager_tokens(model: Decoder, config: Config) -> None:
    prompt = torch.randint(0, config.vocab_size, (2, 5))
    eager = generate(model, prompt, max_new_tokens=20, temperature=0.0)
    assert torch.equal(generate(model, prompt, 20, temperature=0.0, compiled=True), eager)


def test_compiled_generation_needs_the_cache(model: Decoder, config: Config) -> None:
    prompt = torch.randint(0, config.vocab_size, (2, 5))
    with pytest.raises(ValueError, match="use_cache"):
        generate(model, prompt, 4, temperature=0.0, use_cache=False, compiled=True)


PROMPTS = [[5, 1, 9], [2, 8, 3, 3, 7, 1, 4], [6], [0, 4, 4, 2, 9]]


@pytest.mark.parametrize("use_fast_kernels", [True, False])
@pytest.mark.parametrize(("use_cache", "compiled"), [(True, False), (False, False), (True, True)])
def test_left_padded_batch_generates_each_prompt_as_alone(
    config: Config, use_fast_kernels: bool, use_cache: bool, compiled: bool
) -> None:
    torch.manual_seed(0)
    model = Decoder(config, use_fast_kernels).eval()
    tokens, pad = left_pad(PROMPTS)
    logits = model(tokens, pad=pad)
    assert torch.isfinite(logits).all()  # padding queries see themselves: no empty rows
    alone = torch.stack([model(torch.tensor([p]))[0, -1] for p in PROMPTS])
    torch.testing.assert_close(logits[:, -1], alone, atol=1e-5, rtol=1e-5)
    out = generate(model, tokens, 12, 0.0, use_cache=use_cache, compiled=compiled, pad=pad)
    for row, prompt, n in zip(out, PROMPTS, pad.tolist(), strict=True):
        assert row[n:].tolist() == generate(model, torch.tensor([prompt]), 12, 0.0)[0].tolist()


def test_padding_is_validated(model: Decoder) -> None:
    with pytest.raises(ValueError, match="empty"):
        left_pad([[1, 2], []])
    tokens, pad = left_pad(PROMPTS)
    with pytest.raises(ValueError, match="pad"):
        model(tokens, pad=pad[:2])
    with pytest.raises(ValueError, match="pad"):
        generate(model, tokens, 2, 0.0, pad=torch.full_like(pad, tokens.shape[1]))
