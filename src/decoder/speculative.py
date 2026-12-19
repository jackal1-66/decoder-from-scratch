"""Speculative decoding: a small draft model proposes tokens, the model checks them.

Generating a token costs one forward pass of the model, however few tokens that pass
processes, as long as the GPU is not saturated: a decoding step is limited by reading the
weights and launching kernels, not by arithmetic. Speculative decoding (Leviathan et al.,
2023; Chen et al., 2023) uses that. Each round:

1. The draft model, cheaper than the target, generates ``k`` tokens one by one.
2. The target scores all of them in one forward pass, which gives its distribution at
   each of the k drafted positions and one more.
3. Drafted tokens are accepted from the left while they pass the test below. At the
   first rejection the target supplies a token instead; if all k pass, the extra
   distribution gives a (k + 1)-th token for free.

Every round therefore yields between 1 and k + 1 tokens for one target pass.

The test keeps the output distribution *exactly* the target's. Greedy: a drafted token
is accepted if it is the target's argmax. Sampling: a token x drafted with probability
q(x), where the target gives p(x), is accepted with probability min(1, p(x) / q(x)); on
rejection the replacement is drawn from max(0, p - q), renormalised. Then
P(output = x) = q(x) min(1, p(x)/q(x)) + (1 - Σ_y min(q(y), p(y))) · max(0, p(x) - q(x))
/ Σ_y max(0, p(y) - q(y)) = min(q(x), p(x)) + max(0, p(x) - q(x)) = p(x), because both
sums equal the total variation distance between p and q.

Rows of a batch accept different numbers of tokens; every row keeps as many as the row
that accepted fewest, plus one. That stays exact, because each output token is a correct
sample from the target given the tokens before it, whatever happens after it.

Rejected tokens need no undo in the KV caches: a cache stores keys at the positions it is
given, so the next round simply overwrites them.
"""

import torch
from torch import Tensor

from decoder.model import Decoder, KVCache
from decoder.sampling import filter_logits
from decoder.speculative_stats import SpeculativeStats

__all__ = ["SpeculativeStats", "accept_or_resample", "probabilities", "speculative_generate"]


def probabilities(
    logits: Tensor, temperature: float, top_k: int | None = None, top_p: float | None = None
) -> Tensor:
    """The distribution ``sample_next`` draws from, for logits (..., V)."""
    shape = logits.shape
    flat = filter_logits(logits.reshape(-1, shape[-1]).float() / temperature, top_k, top_p)
    return torch.softmax(flat, dim=-1).reshape(shape)


def accept_or_resample(
    p: Tensor, q: Tensor, drafted: Tensor, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """The acceptance test for drafted tokens (B, k) drawn from q (B, k, V), with target
    distributions p (B, k, V). Returns whether each token is accepted (B, k) and, for every
    position, the replacement to use if it is the first rejected one (B, k)."""
    p_drafted = p.gather(-1, drafted[..., None]).squeeze(-1)
    q_drafted = q.gather(-1, drafted[..., None]).squeeze(-1)
    u = torch.rand(drafted.shape, device=p.device, generator=generator)
    accepted = u * q_drafted < p_drafted  # u < p/q, without dividing by q
    residual = (p - q).clamp(min=0)
    total = residual.sum(-1, keepdim=True)
    # p == q leaves no residual, and then nothing can be rejected; fall back to p.
    residual = torch.where(total > 0, residual / total.clamp(min=1e-30), p)
    flat = residual.reshape(-1, residual.shape[-1])
    replacement = torch.multinomial(flat, 1, generator=generator).reshape(drafted.shape)
    return accepted, replacement


@torch.no_grad()
def speculative_generate(
    target: Decoder,
    draft: Decoder,
    prompt: Tensor,
    max_new_tokens: int,
    draft_tokens: int = 4,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
    pad: Tensor | None = None,
) -> tuple[Tensor, SpeculativeStats]:
    """Extend prompt (B, T0) by max_new_tokens tokens from ``target``, drafting with
    ``draft``. Same arguments and output distribution as ``generate`` (with greedy
    decoding, the same tokens); also returns the acceptance statistics."""
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("target and draft must share the vocabulary")
    max_len = min(target.config.max_seq_len, draft.config.max_seq_len)
    if prompt.shape[1] + max_new_tokens > max_len:
        raise ValueError("prompt + new tokens exceed max_seq_len")
    if draft_tokens < 1:
        raise ValueError("draft_tokens must be at least 1")
    target.eval()
    draft.eval()
    B, device = prompt.shape[0], prompt.device
    target_cache = KVCache(target.config, B, device, target.embed.weight.dtype)
    draft_cache = KVCache(draft.config, B, device, draft.embed.weight.dtype)
    stats = SpeculativeStats()

    def pick(logits: Tensor) -> tuple[Tensor, Tensor | None]:
        """A token from logits (B, V) and, when sampling, the distribution it came from."""
        if temperature == 0.0:
            return logits.argmax(-1), None
        probs = probabilities(logits, temperature, top_k, top_p)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1), probs

    # Prefill both models with the prompt. `*_seen` counts the tokens whose keys a cache
    # holds; `*_logits` is that model's prediction for the token after them.
    tokens = prompt
    target_logits = target(prompt, cache=target_cache, pad=pad)[:, -1]
    draft_logits = draft(prompt, cache=draft_cache, pad=pad)[:, -1]
    target_seen = draft_seen = prompt.shape[1]
    while tokens.shape[1] < prompt.shape[1] + max_new_tokens:
        n = tokens.shape[1]
        k = min(draft_tokens, prompt.shape[1] + max_new_tokens - n)
        # 1. Draft k tokens. The draft first catches up on tokens it has not stored.
        if draft_seen < n:
            draft_logits = draft(tokens[:, draft_seen:], start=draft_seen, cache=draft_cache,
                                 pad=pad)[:, -1]  # fmt: skip
        drafted, q = [], []
        for i in range(k):
            token, probs = pick(draft_logits)
            drafted.append(token)
            if probs is not None:
                q.append(probs)
            if i < k - 1:
                draft_logits = draft(token[:, None], start=n + i, cache=draft_cache,
                                     pad=pad)[:, -1]  # fmt: skip
        draft_seen = n + k - 1
        proposal = torch.stack(drafted, dim=1)  # (B, k)
        # 2. One target pass over its missing tokens and the k drafts: logits for the
        #    k drafted positions and the one after.
        start = target_seen
        new = torch.cat([tokens[:, start:], proposal], dim=1)
        logits = target(new, start=start, cache=target_cache, pad=pad)
        logits = torch.cat([target_logits[:, None], logits], dim=1)[:, n - start :]
        # 3. Accept from the left; at the first rejection take the replacement.
        if temperature == 0.0:
            choice = logits.argmax(-1)  # (B, k + 1): the target's token at each position
            accepted = choice[:, :k] == proposal
            replacement = choice[:, :k]
            bonus = choice[:, k]
        else:
            p = probabilities(logits, temperature, top_k, top_p)
            accepted, replacement = accept_or_resample(p[:, :k], torch.stack(q, 1), proposal,
                                                       generator)  # fmt: skip
            bonus = torch.multinomial(p[:, k], 1, generator=generator).squeeze(-1)
        # Accepted prefix per row; the batch keeps the shortest.
        run = accepted.long().cumprod(dim=1).sum(dim=1)  # (B,)
        keep = int(run.min())
        last = bonus if keep == k else torch.where(run == keep, replacement[:, keep],
                                                   proposal[:, keep])  # fmt: skip
        tokens = torch.cat([tokens, proposal[:, :keep], last[:, None]], dim=1)
        target_logits = logits[:, keep]  # the target's logits after tokens[:, n + keep - 1]
        target_seen = n + keep
        draft_seen = min(draft_seen, n + keep)
        stats.rounds += 1
        stats.drafted += k
        stats.accepted += keep
        stats.passed += run.float().mean().item()
    return tokens[:, : prompt.shape[1] + max_new_tokens], stats
