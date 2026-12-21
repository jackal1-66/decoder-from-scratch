"""Speculative decoding in MLX: the algorithm of ``decoder.speculative``, which explains it.

Random draws take explicit keys, as everywhere in ``decoder_mlx``: the key passed in is
split once per draw, so a key gives the same tokens on every run.
"""

import mlx.core as mx
import numpy as np

from decoder.speculative_stats import SpeculativeStats
from decoder_mlx.model import Decoder, KVCache
from decoder_mlx.sampling import _check_sampling, filter_logits

__all__ = ["SpeculativeStats", "accept_or_resample", "probabilities", "speculative_generate"]


def probabilities(
    logits: mx.array, temperature: float, top_k: int | None = None, top_p: float | None = None
) -> mx.array:
    """The distribution ``sample_next`` draws from, for logits (..., V)."""
    shape = logits.shape
    flat = logits.reshape(-1, shape[-1]).astype(mx.float32) / temperature
    return mx.softmax(filter_logits(flat, top_k, top_p), axis=-1).reshape(shape)


def _draw(probs: mx.array, key: mx.array) -> mx.array:
    """One token per row of probabilities (..., V)."""
    return mx.random.categorical(mx.log(probs), axis=-1, key=key)


def accept_or_resample(
    p: mx.array, q: mx.array, drafted: mx.array, key: mx.array
) -> tuple[mx.array, mx.array]:
    """Drafted tokens (B, k) drawn from q (B, k, V), target distributions p (B, k, V):
    whether each is accepted (B, k), and the replacement for each position (B, k)."""
    u_key, r_key = mx.random.split(key)
    p_drafted = mx.take_along_axis(p, drafted[..., None], axis=-1).squeeze(-1)
    q_drafted = mx.take_along_axis(q, drafted[..., None], axis=-1).squeeze(-1)
    accepted = mx.random.uniform(shape=drafted.shape, key=u_key) * q_drafted < p_drafted
    residual = mx.maximum(p - q, 0.0)
    total = residual.sum(axis=-1, keepdims=True)
    residual = mx.where(total > 0, residual / mx.maximum(total, 1e-30), p)
    return accepted, _draw(residual, r_key)


def speculative_generate(
    target: Decoder,
    draft: Decoder,
    prompt: mx.array,
    max_new_tokens: int,
    draft_tokens: int = 4,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    key: mx.array | None = None,
    pad: mx.array | None = None,
) -> tuple[mx.array, SpeculativeStats]:
    """Extend prompt (B, T0) by max_new_tokens tokens from ``target``, drafting with
    ``draft``; also returns the acceptance statistics. ``key`` is needed if temperature > 0."""
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("target and draft must share the vocabulary")
    max_len = min(target.config.max_seq_len, draft.config.max_seq_len)
    if prompt.shape[1] + max_new_tokens > max_len:
        raise ValueError("prompt + new tokens exceed max_seq_len")
    if draft_tokens < 1:
        raise ValueError("draft_tokens must be at least 1")
    _check_sampling(temperature, top_k, top_p, key, target.config.vocab_size)
    target.eval()
    draft.eval()
    B = prompt.shape[0]
    target_cache = KVCache(target.config, B, target.norm.weight.dtype)
    draft_cache = KVCache(draft.config, B, draft.norm.weight.dtype)
    stats = SpeculativeStats()
    state = {"key": key}

    def next_key() -> mx.array:
        assert state["key"] is not None
        state["key"], sub = mx.random.split(state["key"])
        return sub

    def pick(logits: mx.array) -> tuple[mx.array, mx.array | None]:
        if temperature == 0.0:
            return mx.argmax(logits, axis=-1), None
        probs = probabilities(logits, temperature, top_k, top_p)
        return _draw(probs, next_key()), probs

    tokens = prompt
    target_logits = target(prompt, cache=target_cache, pad=pad)[:, -1]
    draft_logits = draft(prompt, cache=draft_cache, pad=pad)[:, -1]
    target_seen = draft_seen = prompt.shape[1]
    end = prompt.shape[1] + max_new_tokens
    while tokens.shape[1] < end:
        n = tokens.shape[1]
        k = min(draft_tokens, end - n)
        if draft_seen < n:
            draft_logits = draft(tokens[:, draft_seen:], start=draft_seen, cache=draft_cache,
                                 pad=pad)[:, -1]  # fmt: skip
        drafted, q = [], []
        for i in range(k):
            token, probs = pick(draft_logits)
            drafted.append(token.astype(prompt.dtype))
            if probs is not None:
                q.append(probs)
            if i < k - 1:
                draft_logits = draft(drafted[-1][:, None], start=n + i, cache=draft_cache,
                                     pad=pad)[:, -1]  # fmt: skip
        draft_seen = n + k - 1
        proposal = mx.stack(drafted, axis=1)
        start = target_seen
        new = mx.concatenate([tokens[:, start:], proposal], axis=1)
        logits = target(new, start=start, cache=target_cache, pad=pad)
        logits = mx.concatenate([target_logits[:, None], logits], axis=1)[:, n - start :]
        if temperature == 0.0:
            choice = mx.argmax(logits, axis=-1).astype(prompt.dtype)
            accepted = choice[:, :k] == proposal
            replacement, bonus = choice[:, :k], choice[:, k]
        else:
            p = probabilities(logits, temperature, top_k, top_p)
            accepted, replacement = accept_or_resample(p[:, :k], mx.stack(q, axis=1), proposal,
                                                       next_key())  # fmt: skip
            replacement = replacement.astype(prompt.dtype)
            bonus = _draw(p[:, k], next_key()).astype(prompt.dtype)
        run = mx.cumprod(accepted.astype(mx.int32), axis=1).sum(axis=1)
        keep = int(np.array(run.min()))
        if keep == k:
            last = bonus
        else:
            last = mx.where(run == keep, replacement[:, keep], proposal[:, keep])
        tokens = mx.concatenate([tokens, proposal[:, :keep], last[:, None]], axis=1)
        target_logits = logits[:, keep]
        target_seen = n + keep
        draft_seen = min(draft_seen, n + keep)
        mx.eval(tokens, target_logits, draft_logits, target_cache.k, target_cache.v,
                draft_cache.k, draft_cache.v)  # fmt: skip
        stats.rounds += 1
        stats.drafted += k
        stats.accepted += keep
        stats.passed += float(np.array(run.astype(mx.float32).mean()))
    return tokens[:, :end], stats
