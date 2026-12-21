import itertools

import pytest
import torch
from torch import Tensor

from decoder.model import Config, Decoder
from decoder.sampling import generate, left_pad
from decoder.speculative import accept_or_resample, probabilities, speculative_generate


def perturbed(model: Decoder, scale: float, seed: int) -> Decoder:
    """A copy of model with noise on every weight: a draft that agrees most of the time."""
    torch.manual_seed(seed)
    copy = Decoder(model.config).eval()
    copy.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in copy.parameters():
            p.add_(scale * torch.randn_like(p))
    return copy


@pytest.mark.parametrize("scale", [0.0, 0.02, 1.0])  # same model, close, unrelated
@pytest.mark.parametrize("draft_tokens", [1, 3, 8])
def test_greedy_gives_the_target_tokens(model: Decoder, scale: float, draft_tokens: int) -> None:
    draft = perturbed(model, scale, seed=1)
    prompt = torch.randint(
        0, model.config.vocab_size, (3, 5), generator=torch.Generator().manual_seed(0)
    )
    expected = generate(model, prompt, 20, temperature=0.0)
    tokens, stats = speculative_generate(model, draft, prompt, 20, draft_tokens)
    torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
    assert stats.accepted + stats.rounds >= 20  # every round yields accepted + 1 tokens
    if scale == 0.0:
        assert stats.acceptance_rate == 1.0
        assert stats.rounds == -(-20 // (draft_tokens + 1))


def reference_greedy_rounds(target: Decoder, draft: Decoder, prompt: Tensor, n: int, k: int
                            ) -> tuple[int, int]:  # fmt: skip
    """Rounds and accepted tokens of greedy speculative decoding of one row, without caches."""
    tokens, rounds, accepted = prompt, 0, 0
    while tokens.shape[1] < prompt.shape[1] + n:
        k_round = min(k, prompt.shape[1] + n - tokens.shape[1])
        proposal = generate(draft, tokens, k_round, 0.0, use_cache=False)[:, tokens.shape[1] :]
        with torch.no_grad():
            choice = target(torch.cat([tokens, proposal], 1))[:, tokens.shape[1] - 1 :].argmax(-1)
        keep = int((choice[0, :k_round] == proposal[0]).long().cumprod(0).sum())
        tokens = torch.cat([tokens, choice[:, : keep + 1]], 1)
        rounds, accepted = rounds + 1, accepted + keep
    return rounds, accepted


@pytest.mark.parametrize("scale", [0.03, 0.05])
@pytest.mark.parametrize("draft_tokens", [1, 3, 8])
def test_greedy_statistics_match_a_reference_without_caches(
    model: Decoder, scale: float, draft_tokens: int
) -> None:
    # The output is right whatever the draft proposes; this checks that the draft proposes
    # its own greedy tokens, i.e. that its cache follows the accepted text.
    draft = perturbed(model, scale, seed=1)
    for seed in range(3):
        gen = torch.Generator().manual_seed(seed)
        prompt = torch.randint(0, model.config.vocab_size, (1, 5), generator=gen)
        _, stats = speculative_generate(model, draft, prompt, 25, draft_tokens)
        expected = reference_greedy_rounds(model, draft, prompt, 25, draft_tokens)
        assert (stats.rounds, stats.accepted) == expected


def test_greedy_with_the_model_as_its_own_draft(model: Decoder) -> None:
    prompt = torch.zeros((1, 3), dtype=torch.long)
    tokens, stats = speculative_generate(model, model, prompt, 12, draft_tokens=3)
    torch.testing.assert_close(tokens, generate(model, prompt, 12, temperature=0.0))
    assert stats.acceptance_rate == 1.0


def test_greedy_with_left_padded_prompts(model: Decoder) -> None:
    draft = perturbed(model, 0.02, seed=1)
    tokens, pad = left_pad([[1, 2, 3, 4, 5, 6], [7, 8], [9, 10, 11]])
    expected = generate(model, tokens, 15, temperature=0.0, pad=pad)
    out, _ = speculative_generate(model, draft, tokens, 15, 4, pad=pad)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_acceptance_test_reproduces_the_target_distribution() -> None:
    # One position, 4 tokens: draft from q, accept or replace; the result must follow p.
    p = torch.tensor([0.1, 0.5, 0.0, 0.4])
    q = torch.tensor([0.4, 0.2, 0.3, 0.1])
    n = 200_000
    gen = torch.Generator().manual_seed(0)
    drafted = torch.multinomial(q, n, replacement=True, generator=gen)[:, None]
    accepted, replacement = accept_or_resample(p.expand(n, 1, 4), q.expand(n, 1, 4), drafted, gen)
    out = torch.where(accepted, drafted, replacement)[:, 0]
    freq = torch.bincount(out, minlength=4).float() / n
    torch.testing.assert_close(freq, p, atol=0.005, rtol=0)
    # The acceptance rate is 1 - total variation distance = sum of min(p, q).
    assert abs(accepted.float().mean().item() - torch.minimum(p, q).sum().item()) < 0.005


def test_sampling_gives_the_target_distribution_of_whole_sequences() -> None:
    # A 4-token vocabulary, so the target's exact probability of every 3-token
    # continuation can be enumerated; 20,000 sampled rows must match it.
    config = Config(vocab_size=4, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
                    max_seq_len=16)  # fmt: skip
    torch.manual_seed(0)
    target, draft = Decoder(config).eval(), Decoder(config).eval()
    temperature = 0.3  # sharper distributions: target and draft disagree more
    prompt = torch.tensor([[1, 2]])
    exact = torch.zeros(4, 4, 4)
    with torch.no_grad():
        for seq in itertools.product(range(4), repeat=3):
            x = torch.cat([prompt, torch.tensor([seq])], dim=1)
            p = probabilities(target(x)[0, 1:4], temperature)
            exact[seq] = p[0, seq[0]] * p[1, seq[1]] * p[2, seq[2]]
    n = 20_000
    gen = torch.Generator().manual_seed(0)
    out, stats = speculative_generate(target, draft, prompt.expand(n, 2), 3, draft_tokens=2,
                                      temperature=temperature, generator=gen)  # fmt: skip
    index = out[:, 2] * 16 + out[:, 3] * 4 + out[:, 4]
    freq = torch.bincount(index, minlength=64).float() / n
    torch.testing.assert_close(freq, exact.flatten(), atol=0.01, rtol=0)
    assert 0.0 < stats.row_acceptance_rate < 1.0  # both outcomes of the test were exercised


def test_sampling_with_the_model_as_its_own_draft_accepts_everything(model: Decoder) -> None:
    prompt = torch.zeros((2, 3), dtype=torch.long)
    gen = torch.Generator().manual_seed(0)
    _, stats = speculative_generate(model, model, prompt, 12, 3, temperature=1.0, top_k=10,
                                    generator=gen)  # fmt: skip
    assert stats.acceptance_rate == 1.0


def test_arguments_are_checked(model: Decoder, config: Config) -> None:
    prompt = torch.zeros((1, 3), dtype=torch.long)
    other = Decoder(Config(**{**config.__dict__, "vocab_size": 60}))
    with pytest.raises(ValueError, match="vocabulary"):
        speculative_generate(model, other, prompt, 4)
    with pytest.raises(ValueError, match="max_seq_len"):
        speculative_generate(model, model, prompt, config.max_seq_len)
    with pytest.raises(ValueError, match="draft_tokens"):
        speculative_generate(model, model, prompt, 4, draft_tokens=0)
