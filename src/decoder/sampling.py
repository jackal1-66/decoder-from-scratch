"""Turning logits into text: greedy decoding, temperature, top-k, top-p, and the KV cache.

Sampling controls
-----------------
The model outputs logits z; probabilities are softmax(z / τ).

* **Temperature τ.** τ -> 0 is greedy (always the most likely token); τ = 1 samples the
  model's own distribution; τ > 1 flattens it. Physically: a Boltzmann distribution with
  energies -z at temperature τ.
* **Top-k** keeps only the k most likely tokens, cutting the long tail of individually
  unlikely tokens that together carry real probability mass (and produce nonsense).
* **Top-p (nucleus)** keeps the smallest set of tokens whose probabilities sum to >= p.
  Unlike top-k it adapts: few candidates when the model is confident, many when not.

Filters are applied in that order: temperature, top-k, top-p, then renormalise and draw.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from decoder.model import Decoder, KVCache


def filter_logits(logits: Tensor, top_k: int | None = None, top_p: float | None = None) -> Tensor:
    """Set excluded tokens' logits to -inf. logits: (B, V)."""
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token if the tokens *before* it already reach p; the most likely token
        # is therefore always kept.
        mass_before = probs.cumsum(dim=-1) - probs
        sorted_logits = sorted_logits.masked_fill(mass_before >= top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


def sample_next(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """One token per row of logits (B, V) -> (B,)."""
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(filter_logits(logits.float() / temperature, top_k, top_p), dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def left_pad(prompts: Sequence[Sequence[int]], pad_token: int = 0) -> tuple[Tensor, Tensor]:
    """Prompts of different lengths as one batch: (B, max length) tokens, each row
    left-padded with ``pad_token``, and the number of padding tokens per row (B,)."""
    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("need at least one prompt, and no empty prompt")
    width = max(len(p) for p in prompts)
    pad = torch.tensor([width - len(p) for p in prompts])
    tokens = torch.tensor([[pad_token] * (width - len(p)) + list(p) for p in prompts])
    return tokens, pad


def _decode_step(
    model: Decoder, token: Tensor, position: int | Tensor, cache: KVCache, pad: Tensor | None
) -> Tensor:
    return model(token, start=position, cache=cache, pad=pad)[:, -1]


# Compiled on first use. A module-level function, so that later generate calls reuse the
# compiled code instead of tracing a new closure each time.
_compiled_decode_step = torch.compile(_decode_step)


@torch.no_grad()
def generate(
    model: Decoder,
    prompt: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
    compiled: bool = False,
    pad: Tensor | None = None,
) -> Tensor:
    """Extend prompt (B, T0) by max_new_tokens tokens.

    With the cache: one forward pass over the prompt ("prefill"), then one pass per new
    token over that token alone ("decode"). Without: a full pass over the whole sequence
    for every token. Both give the same logits; ``tests/test_sampling.py`` checks it.

    ``compiled`` runs the decoding step through ``torch.compile`` (the first call compiles,
    which takes seconds). It needs the cache, which then keeps a fixed shape and gets the
    position as a tensor, so that one compiled step serves every position.

    ``pad`` (B,): the prompt rows are left-padded by that many tokens (see ``left_pad``);
    the output rows keep the padding.
    """
    if prompt.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prompt + new tokens exceed max_seq_len")
    if compiled and not use_cache:
        raise ValueError("compiled decoding needs use_cache=True")
    if pad is not None:
        pad = pad.to(prompt.device)
        if pad.shape != (prompt.shape[0],) or not bool(
            ((pad >= 0) & (pad < prompt.shape[1])).all()
        ):
            raise ValueError("pad must be (B,) with 0 <= pad < prompt length")
    model.eval()
    tokens = prompt
    if use_cache:
        dtype = model.embed.weight.dtype
        cache = KVCache(model.config, prompt.shape[0], prompt.device, dtype, fixed_shape=compiled)
        step = _compiled_decode_step if compiled else _decode_step
        logits = model(prompt, start=0, cache=cache, pad=pad)[:, -1]
        for _ in range(max_new_tokens):
            nxt = sample_next(logits, temperature, top_k, top_p, generator)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            position = tokens.shape[1] - 1
            start = torch.tensor(position, device=prompt.device) if compiled else position
            logits = step(model, nxt[:, None], start, cache, pad)
    else:
        for _ in range(max_new_tokens):
            logits = model(tokens, pad=pad)[:, -1]
            nxt = sample_next(logits, temperature, top_k, top_p, generator)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
    return tokens
