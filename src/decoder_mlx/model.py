"""The decoder of ``decoder.model`` in MLX: same architecture, ``Config`` and parameter names.

Shape names as in ``decoder.model``: B batch, T new tokens, S tokens seen so far, H query
heads, K key/value heads, D head size, C model width, V vocabulary.

Two implementations of the position-dependent parts, selected by ``use_fast_kernels``:

* explicit: RoPE with precomputed cos/sin tables and attention as masked softmax, written
  out exactly as in the PyTorch model;
* fast (the default): ``mx.fast.rope`` and ``mx.fast.scaled_dot_product_attention``.

Both give the same result (``tests/test_mlx_model.py``). Two conventions matter for that:

* RoPE layout. This model rotates the pairs (i, i + D/2) ("half-split", as GPT-NeoX and
  Llama in Hugging Face do), which is ``mx.fast.rope(..., traditional=False)``.
  ``traditional=True`` rotates the adjacent pairs (2i, 2i + 1) of the original RoPE paper
  and would silently give a different model.
* Causal mask with a cache. With T new queries and S = start + T keys, query i may see
  keys up to start + i: the mask is aligned to the bottom-right corner of the T x S score
  matrix, which is what ``mask="causal"`` does in ``mx.fast.scaled_dot_product_attention``.

The fast attention kernel has no dropout, so while training with ``dropout > 0`` attention
falls back to the explicit path.
"""

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from decoder.config import Config


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        # Computed in float32: squaring fp16 activations overflows easily.
        x32 = x.astype(mx.float32)
        normed = x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + self.eps)
        return normed.astype(x.dtype) * self.weight


def rope_tables(head_dim: int, max_seq_len: int, base: float) -> tuple[mx.array, mx.array]:
    """cos and sin of the rotation angles, shape (max_seq_len, head_dim).

    Dimension pair i rotates at frequency ``base^(-2i/head_dim)``; see ``decoder.model``.
    """
    inv_freq = base ** (-mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim)
    angles = mx.arange(max_seq_len, dtype=mx.float32)[:, None] * inv_freq[None, :]
    angles = mx.concatenate([angles, angles], axis=-1)  # pairs are (i, i + head_dim/2)
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate each pair (i, i + D/2) of ``x`` (B, heads, T, D) by its position's angle."""
    half = x.shape[-1] // 2
    rotated = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


class KVCache:
    """Keys and values of every layer for all positions processed so far.

    The buffers are preallocated to ``max_seq_len`` as in the PyTorch cache. MLX arrays
    are immutable values: slice assignment rebinds ``self.k[layer]`` to a new array in the
    lazy graph rather than writing into the old buffer, and MLX reuses the buffer when
    the old array has no other reference.

    With ``fixed_shape``, ``update`` returns the whole ``max_seq_len`` buffer instead of
    the positions written so far, as in the PyTorch cache: every decoding step then has
    the same shapes, which ``mx.compile`` needs.
    """

    def __init__(
        self, config: Config, batch: int, dtype: mx.Dtype = mx.float32, fixed_shape: bool = False
    ) -> None:
        if batch < 1:
            raise ValueError(f"batch must be positive, got {batch}")
        self.batch = batch
        self.fixed_shape = fixed_shape
        shape = (batch, config.n_kv_heads, config.max_seq_len, config.head_dim)
        self.k = [mx.zeros(shape, dtype=dtype) for _ in range(config.n_layers)]
        self.v = [mx.zeros(shape, dtype=dtype) for _ in range(config.n_layers)]

    def update(
        self, layer: int, start: int | mx.array, k: mx.array, v: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Store k, v (B, K, T, D) at positions start..start+T; return the keys and values
        of positions 0..start+T, or of all ``max_seq_len`` positions if fixed_shape.

        ``start`` may be an array only with fixed_shape (compiled decoding).
        """
        offset = mx.array(start, dtype=mx.int32).reshape(1)
        self.k[layer] = mx.slice_update(self.k[layer], k, offset, axes=(2,))
        self.v[layer] = mx.slice_update(self.v[layer], v, offset, axes=(2,))
        if self.fixed_shape:
            return self.k[layer], self.v[layer]
        assert isinstance(start, int), "an array start needs a fixed_shape cache"
        end = start + k.shape[2]
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class Attention(nn.Module):
    def __init__(self, config: Config, layer: int, use_fast_kernels: bool) -> None:
        super().__init__()
        self.layer = layer
        self.n_heads, self.n_kv_heads, self.head_dim = (
            config.n_heads, config.n_kv_heads, config.head_dim,
        )  # fmt: skip
        self.rope_base = config.rope_base
        self.attn_dropout = config.dropout
        self.use_fast_kernels = use_fast_kernels
        self.wq = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * config.head_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        start: int | mx.array,
        cache: KVCache | None,
        mask: mx.array | None,
    ) -> mx.array:
        """``cos``, ``sin``: rotation tables (T, D) of the T positions start..start+T.
        ``mask``: True where a query may see a key, (T, S) or (B, 1, T, S); None for the
        plain causal mask of the T queries over themselves."""
        B, T, _ = x.shape
        H, K, D = self.n_heads, self.n_kv_heads, self.head_dim
        q = self.wq(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)  # (B, H, T, D)
        k = self.wk(x).reshape(B, T, K, D).transpose(0, 2, 1, 3)  # (B, K, T, D)
        v = self.wv(x).reshape(B, T, K, D).transpose(0, 2, 1, 3)

        if self.use_fast_kernels:
            q, k = self._fast_rope(q, start), self._fast_rope(k, start)
        else:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(self.layer, start, k, v)  # now (B, K, S, D)

        if self.use_fast_kernels and not (self.training and self.attn_dropout > 0):
            # Handles GQA (K < H) itself, without materialising repeated keys and values.
            # "causal" aligns the mask bottom-right, so it is also right for a cache
            # filled from position 0; the explicit mask covers everything else.
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1 / math.sqrt(D), mask="causal" if mask is None else mask
            )
        else:
            out = self._explicit_attention(q, k, v, mask)
        return self.wo(out.transpose(0, 2, 1, 3).reshape(B, T, H * D))

    def _fast_rope(self, x: mx.array, start: int | mx.array) -> mx.array:
        # traditional=False: half-split pairs (i, i + D/2), as apply_rope.
        return mx.fast.rope(
            x, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=start
        )

    def _explicit_attention(
        self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None
    ) -> mx.array:
        if mask is None:  # causal, bottom-right aligned as mask="causal"
            T, S = q.shape[2], k.shape[2]
            mask = mx.arange(S)[None, :] <= mx.arange(S - T, S)[:, None]
        # GQA: each group of H/K query heads reads the same key/value head.
        group = self.n_heads // self.n_kv_heads
        k = mx.repeat(k, group, axis=1)  # (B, H, S, D)
        v = mx.repeat(v, group, axis=1)
        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)  # (B, H, T, S)
        scores = mx.where(mask, scores, -mx.inf)
        weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
        out: mx.array = self.dropout(weights) @ v  # (B, H, T, D)
        return out


class SwiGLU(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)  # gate
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=False)  # value
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)  # back to the stream
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x: mx.array) -> mx.array:
        out: mx.array = self.dropout(self.w2(nn.silu(self.w1(x)) * self.w3(x)))
        return out


class Block(nn.Module):
    def __init__(self, config: Config, layer: int, use_fast_kernels: bool) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = Attention(config, layer, use_fast_kernels)
        self.ff_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ff = SwiGLU(config)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        start: int | mx.array,
        cache: KVCache | None,
        mask: mx.array | None,
    ) -> mx.array:
        x = x + self.attn(self.attn_norm(x), cos, sin, start, cache, mask)
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    """Decoder-only transformer; see ``decoder.model.Decoder`` for the architecture.

    Parameters are named as in the PyTorch ``state_dict`` (``embed.weight``,
    ``blocks.0.attn.wq.weight``, ...). The output head is tied to the embedding and has no
    parameter of its own: logits are ``embed.as_linear(x)``. Like an ``nn.Module`` in
    PyTorch, a new model is in training mode; call ``eval()`` before inference if
    ``config.dropout > 0``.
    """

    def __init__(self, config: Config, use_fast_kernels: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = [Block(config, i, use_fast_kernels) for i in range(config.n_layers)]
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        # The leading underscore keeps the tables out of parameters(): not trained, not saved.
        self._cos, self._sin = rope_tables(config.head_dim, config.max_seq_len, config.rope_base)
        self._init_weights()

    def _init_weights(self) -> None:
        # As in decoder.model: N(0, 0.02), residual projections scaled down by depth.
        for _, module in self.named_modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                module.weight = 0.02 * mx.random.normal(module.weight.shape)
        for block in self.blocks:
            for proj in (block.attn.wo, block.ff.w2):
                std = 0.02 / math.sqrt(2 * self.config.n_layers)
                proj.weight = std * mx.random.normal(proj.weight.shape)

    def __call__(
        self,
        tokens: mx.array,
        start: int | mx.array = 0,
        cache: KVCache | None = None,
        pad: mx.array | None = None,
    ) -> mx.array:
        """Logits (B, T, V) for integer tokens (B, T) occupying positions start..start+T.

        Shapes and dtypes are checked; token values are not, because that would force an
        evaluation on every call (``decoder_mlx.sampling.generate`` checks its prompt).
        ``start`` may be a 0-d integer array when ``cache`` has a fixed shape: then one
        ``mx.compile``-d decoding step serves every position. It is not range-checked
        either, for the same reason. ``pad`` (B,): row b starts with pad[b] padding tokens,
        which no position attends to (see ``decoder.model.Decoder.forward``).
        """
        if tokens.ndim != 2 or not mx.issubdtype(tokens.dtype, mx.integer):
            raise ValueError(
                f"tokens must be an integer array of shape (B, T), got {tokens.dtype} "
                f"{tokens.shape}"
            )
        T = tokens.shape[1]
        if isinstance(start, int):
            if start < 0:
                raise ValueError(f"start must be non-negative, got {start}")
            if start + T > self.config.max_seq_len:
                raise ValueError(
                    f"positions {start}..{start + T} exceed max_seq_len {self.config.max_seq_len}"
                )
        elif cache is None or not cache.fixed_shape:
            raise ValueError("an array start needs a KVCache with fixed_shape=True")
        if cache is not None and cache.batch != tokens.shape[0]:
            raise ValueError(f"cache batch {cache.batch} != tokens batch {tokens.shape[0]}")
        positions = start + mx.arange(T)
        if pad is not None and pad.shape != (tokens.shape[0],):
            raise ValueError(f"pad must have shape ({tokens.shape[0]},), got {pad.shape}")
        mask = self._attention_mask(start, positions, cache, pad)
        cos, sin = self._cos[positions], self._sin[positions]
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, cos, sin, start, cache, mask)
        logits: mx.array = self.embed.as_linear(self.norm(x))
        return logits

    def _attention_mask(
        self,
        start: int | mx.array,
        positions: mx.array,
        cache: KVCache | None,
        pad: mx.array | None,
    ) -> mx.array | None:
        """True where query i may see key j: (T, S), or (B, 1, T, S) with padding; None for
        the causal mask aligned bottom-right (no cache, or a cache that grows)."""
        if cache is None:
            key_pos = positions
        elif cache.fixed_shape:
            # All positions: those not yet written are later than every query and
            # masked like the future.
            key_pos = mx.arange(self.config.max_seq_len)
        else:
            assert isinstance(start, int)  # checked in __call__
            key_pos = mx.arange(start + positions.shape[0])
        if pad is None:
            if cache is None or not cache.fixed_shape:
                return None
            return key_pos[None, :] <= positions[:, None]
        allowed = key_pos[None, :] <= positions[:, None]  # (T, S)
        # Padding keys are hidden; every query still sees itself, so that a padding query
        # has at least one key (an all-masked row would give NaN, which spreads).
        not_padding = key_pos[None, None, :] >= pad[:, None, None]  # (B, 1, S)
        itself = key_pos[None, :] == positions[:, None]  # (T, S)
        return ((allowed & not_padding) | itself)[:, None]  # (B, 1, T, S)

    def num_parameters(self) -> int:
        return sum(p.size for p in flat_parameters(self.parameters()).values())


def flat_parameters(tree: dict[str, Any]) -> dict[str, mx.array]:
    """A parameter tree (``module.parameters()``, gradients, ...) by dotted name.

    The names are those of a PyTorch ``state_dict``: ``blocks.0.attn.wq.weight``.
    """
    flat = tree_flatten(tree, destination={})
    assert isinstance(flat, dict)  # tree_flatten returns the type of `destination`
    return flat
