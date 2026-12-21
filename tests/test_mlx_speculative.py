import itertools

import mlx.core as mx
import numpy as np
import pytest
import torch

from decoder.config import Config
from decoder.model import Decoder as TorchDecoder
from decoder.speculative import speculative_generate as torch_speculative_generate
from decoder_mlx.convert import torch_to_mlx
from decoder_mlx.model import Decoder
from decoder_mlx.sampling import generate, left_pad
from decoder_mlx.speculative import accept_or_resample, probabilities, speculative_generate


def as_mlx(model: TorchDecoder) -> Decoder:
    converted = Decoder(model.config)
    converted.load_weights(list(torch_to_mlx(model.state_dict(), model.config).items()))
    converted.eval()
    return converted


def torch_pair(config: Config, scale: float) -> tuple[TorchDecoder, TorchDecoder]:
    """A target and a draft made by adding noise to its weights."""
    torch.manual_seed(0)
    target, draft = TorchDecoder(config).eval(), TorchDecoder(config).eval()
    draft.load_state_dict(target.state_dict())
    torch.manual_seed(1)
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(scale * torch.randn_like(p))
    return target, draft


def equal(a: mx.array, b: mx.array) -> bool:
    return bool(np.array_equal(np.array(a), np.array(b)))


@pytest.mark.parametrize("scale", [0.0, 0.05, 1.0])
@pytest.mark.parametrize("draft_tokens", [1, 4])
def test_greedy_gives_the_target_tokens_and_the_pytorch_statistics(
    config: Config, scale: float, draft_tokens: int
) -> None:
    torch_target, torch_draft = torch_pair(config, scale)
    target, draft = as_mlx(torch_target), as_mlx(torch_draft)
    prompt = np.random.default_rng(0).integers(0, config.vocab_size, (2, 5))
    tokens, stats = speculative_generate(target, draft, mx.array(prompt, dtype=mx.int32), 20,
                                         draft_tokens)  # fmt: skip
    assert equal(tokens, generate(target, mx.array(prompt, dtype=mx.int32), 20, 0.0))
    torch_tokens, torch_stats = torch_speculative_generate(
        torch_target, torch_draft, torch.tensor(prompt), 20, draft_tokens
    )
    assert np.array_equal(np.array(tokens), torch_tokens.numpy())
    assert stats == torch_stats


def test_greedy_with_left_padded_prompts(config: Config) -> None:
    target, draft = (as_mlx(m) for m in torch_pair(config, 0.05))
    tokens, pad = left_pad([[1, 2, 3, 4, 5, 6], [7, 8], [9, 10, 11]])
    out, _ = speculative_generate(target, draft, tokens, 15, 4, pad=pad)
    assert equal(out, generate(target, tokens, 15, 0.0, pad=pad))


def test_acceptance_test_reproduces_the_target_distribution() -> None:
    p = mx.array([0.1, 0.5, 0.0, 0.4])
    q = mx.array([0.4, 0.2, 0.3, 0.1])
    n = 200_000
    draft_key, test_key = mx.random.split(mx.random.key(0))
    drafted = mx.random.categorical(mx.log(q), shape=(n, 1), key=draft_key)
    full = (n, 1, 4)
    accepted, replacement = accept_or_resample(
        mx.broadcast_to(p, full), mx.broadcast_to(q, full), drafted, test_key
    )
    out = np.array(mx.where(accepted, drafted, replacement))[:, 0]
    np.testing.assert_allclose(np.bincount(out, minlength=4) / n, np.array(p), atol=0.005)


def test_sampling_gives_the_target_distribution_of_whole_sequences() -> None:
    config = Config(vocab_size=4, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
                    max_seq_len=16)  # fmt: skip
    mx.random.seed(0)
    target, draft = Decoder(config), Decoder(config)
    target.eval()
    draft.eval()
    temperature = 0.3
    exact = np.zeros((4, 4, 4))
    for seq in itertools.product(range(4), repeat=3):
        p = np.array(probabilities(target(mx.array([[1, 2, *seq]]))[0, 1:4], temperature))
        exact[seq] = p[0, seq[0]] * p[1, seq[1]] * p[2, seq[2]]
    n = 20_000
    prompt = mx.broadcast_to(mx.array([[1, 2]], dtype=mx.int32), (n, 2))
    out, stats = speculative_generate(target, draft, prompt, 3, 2, temperature=temperature,
                                      key=mx.random.key(0))  # fmt: skip
    seqs = np.array(out[:, 2:])
    freq = np.bincount(seqs[:, 0] * 16 + seqs[:, 1] * 4 + seqs[:, 2], minlength=64) / n
    np.testing.assert_allclose(freq, exact.flatten(), atol=0.01)
    assert 0.0 < stats.row_acceptance_rate < 1.0


def test_sampling_is_reproducible_and_needs_a_key(config: Config) -> None:
    target, draft = (as_mlx(m) for m in torch_pair(config, 0.05))
    prompt = mx.zeros((2, 3), dtype=mx.int32)
    a, _ = speculative_generate(target, draft, prompt, 12, 3, 1.0, key=mx.random.key(5))
    b, _ = speculative_generate(target, draft, prompt, 12, 3, 1.0, key=mx.random.key(5))
    assert equal(a, b)
    with pytest.raises(ValueError, match="PRNG key"):
        speculative_generate(target, draft, prompt, 12, 3, 1.0)
