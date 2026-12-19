"""A decoder-only transformer (the architecture family of GPT, Llama, Qwen), from scratch.

Shape names used throughout: B batch, T sequence length (new tokens in this call),
S total length seen so far (cache + new), H query heads, K key/value heads, D head size,
C model width (= H * D), V vocabulary.

Architecture, top to bottom (the "pre-norm Llama" recipe):

    tokens -> embedding
           -> N x [ x = x + Attention(RMSNorm(x));  x = x + SwiGLU(RMSNorm(x)) ]
           -> RMSNorm -> linear head (tied to the embedding) -> logits

* **Pre-norm residual blocks.** Each block adds a correction to a residual stream that
  runs straight from input to output. Normalising the *input* of each sub-layer (rather
  than its output, as the original 2017 transformer did) keeps the residual path an
  identity, so gradients reach early layers undamped and deep stacks train stably.
* **RMSNorm** rescales a vector to unit root-mean-square and multiplies by a learned
  gain. Unlike LayerNorm it does not subtract the mean; it is cheaper and works as well.
* **Causal self-attention** lets position t mix information from positions <= t only.
* **RoPE** (rotary position embedding) encodes position by rotating query and key
  vectors, so attention scores depend on *relative* position (see ``apply_rope``).
* **Grouped-query attention (GQA):** H query heads share K < H key/value heads. The KV
  cache, which dominates inference memory for long contexts, shrinks by H/K.
* **SwiGLU feed-forward:** ``W2 (silu(W1 x) * W3 x)``, a gated MLP; the gate lets the
  network multiply features, which plain ReLU MLPs cannot do in one layer.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from decoder.config import Config as Config  # re-exported: the public name predates config.py


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # Computed in float32: squaring fp16 activations overflows easily.
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def rope_tables(head_dim: int, max_seq_len: int, base: float) -> tuple[Tensor, Tensor]:
    """cos and sin of the rotation angles, shape (max_seq_len, head_dim).

    Dimension pair i rotates at frequency ``base^(-2i/head_dim)``: the first pairs spin
    fast (resolving nearby positions), the last ones slowly (long-range position), like
    the hands of a clock with many hands.
    """
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)  # pairs are (i, i + head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair of dimensions of ``x`` (B, heads, T, D) by its position's angle.

    For one pair, (a, b) -> (a cos θ - b sin θ, a sin θ + b cos θ): a 2-D rotation by θ.
    A query at position m and a key at position n are rotated by mθ and nθ, so their dot
    product depends on (m - n)θ only. That is the whole point: attention scores become a
    function of relative position, with no learned position table to run out of.
    """
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class KVCache:
    """Keys and values of every layer for all positions processed so far.

    Autoregressive generation feeds one new token per step. Without a cache, every step
    recomputes keys and values for the whole prefix: O(S^2) work per token. With it, a
    step computes them for the new token only and attends to the stored ones: O(S).
    Memory: 2 (k and v) x layers x K heads x D x S per sequence, which is why GQA helps.

    With ``fixed_shape``, ``update`` returns the whole ``max_seq_len`` buffer instead of
    the positions written so far. Every decoding step then has the same shapes, which
    compiled decoding needs; the causal mask hides the positions not yet written.
    """

    def __init__(
        self,
        config: Config,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        fixed_shape: bool = False,
    ) -> None:
        shape = (batch, config.n_kv_heads, config.max_seq_len, config.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.n_layers)]
        self.fixed_shape = fixed_shape

    def update(
        self, layer: int, start: int | Tensor, k: Tensor, v: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Store k, v (B, K, T, D) at positions start..start+T; return the keys and values
        of positions 0..start+T, or of all ``max_seq_len`` positions if fixed_shape.

        ``start`` may be a 0-d tensor only with fixed_shape (compiled decoding).
        """
        T = k.shape[2]
        positions = start + torch.arange(T, device=k.device)
        self.k[layer].index_copy_(2, positions, k)
        self.v[layer].index_copy_(2, positions, v)
        if self.fixed_shape:
            return self.k[layer], self.v[layer]
        assert isinstance(start, int), "a tensor start needs a fixed_shape cache"
        return self.k[layer][:, :, : start + T], self.v[layer][:, :, : start + T]


class Attention(nn.Module):
    def __init__(self, config: Config, layer: int, use_fast_kernels: bool = True) -> None:
        super().__init__()
        self.layer = layer
        self.use_fast_kernels = use_fast_kernels
        self.n_heads, self.n_kv_heads, self.head_dim = (
            config.n_heads, config.n_kv_heads, config.head_dim,
        )  # fmt: skip
        self.wq = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * config.head_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        start: int | Tensor,
        cache: KVCache | None,
        mask: Tensor | None,
    ) -> Tensor:
        """``cos``, ``sin``: rotation tables (T, D) of the T positions start..start+T.
        ``mask``: True where a query may see a key, (T, S) or (B, 1, T, S); None for the
        plain causal mask of the T queries over themselves."""
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, K, T, D)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(self.layer, start, k, v)  # now (B, K, S, D)

        # GQA: each group of H/K query heads reads the same key/value head.
        group = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group, dim=1)  # (B, H, S, D)
        v = v.repeat_interleave(group, dim=1)
        if self.use_fast_kernels:
            out = self._fused_attention(q, k, v, mask)
        else:
            out = self._explicit_attention(q, k, v, mask)
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))

    def _fused_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        # One kernel (flash or memory-efficient, when the device has one) that never
        # stores the (T, S) score matrix. is_causal aligns the mask top-left, which is
        # right only when queries and keys are the same positions: mask None.
        dropout = self.dropout.p if self.training else 0.0
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)

    def _explicit_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        if mask is None:
            T = q.shape[2]
            mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        # Scaled dot product: dividing by sqrt(D) keeps the scores' variance ~1 for
        # unit-variance q, k, so the softmax does not saturate as D grows.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, S)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores.float(), dim=-1).type_as(q)
        out: Tensor = self.dropout(weights) @ v  # (B, H, T, D)
        return out


class SwiGLU(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)  # gate
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=False)  # value
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)  # back to the stream
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, config: Config, layer: int, use_fast_kernels: bool = True) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = Attention(config, layer, use_fast_kernels)
        self.ff_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ff = SwiGLU(config)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        start: int | Tensor,
        cache: KVCache | None,
        mask: Tensor | None,
    ) -> Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, start, cache, mask)
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    """The model. ``use_fast_kernels`` selects ``F.scaled_dot_product_attention`` (the
    default) or the attention written out above; both compute the same function."""

    def __init__(self, config: Config, use_fast_kernels: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            Block(config, i, use_fast_kernels) for i in range(config.n_layers)
        )
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying: the output layer scores tokens with the same vectors that embed
        # them. Saves V x C parameters and helps small models.
        self.head.weight = self.embed.weight
        cos, sin = rope_tables(config.head_dim, config.max_seq_len, config.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        # Residual projections start smaller, scaled by depth, so that the variance of
        # the residual stream stays O(1) after summing 2 * n_layers contributions.
        for block in self.blocks:
            assert isinstance(block, Block)
            for proj in (block.attn.wo, block.ff.w2):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        tokens: Tensor,
        start: int | Tensor = 0,
        cache: KVCache | None = None,
        pad: Tensor | None = None,
    ) -> Tensor:
        """Logits (B, T, V) for tokens (B, T) occupying positions start..start+T.

        ``pad`` (B,): row b starts with pad[b] padding tokens (prompts of different
        lengths, left-padded); no position attends to them. Each row's real tokens keep
        their relative positions, and RoPE depends on nothing else, so a padded row gives
        the logits of the unpadded sequence up to rounding.

        ``start`` may be a 0-d integer tensor when ``cache`` has a fixed shape: then one
        compiled decoding step serves every position. It is not range-checked, since
        that would read it back from the device.
        """
        T = tokens.shape[1]
        if isinstance(start, int):
            if start < 0 or start + T > self.config.max_seq_len:
                raise ValueError(
                    f"positions {start}..{start + T} outside 0..{self.config.max_seq_len}"
                )
        elif cache is None or not cache.fixed_shape:
            raise ValueError("a tensor start needs a KVCache with fixed_shape=True")
        positions = start + torch.arange(T, device=tokens.device)
        if pad is not None and pad.shape != (tokens.shape[0],):
            raise ValueError(f"pad must have shape ({tokens.shape[0]},), got {tuple(pad.shape)}")
        mask = self._attention_mask(start, positions, cache, pad)
        cos, sin = self.get_buffer("cos")[positions], self.get_buffer("sin")[positions]
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, cos, sin, start, cache, mask)
        return self.head(self.norm(x))

    def _attention_mask(
        self, start: int | Tensor, positions: Tensor, cache: KVCache | None, pad: Tensor | None
    ) -> Tensor | None:
        """True where query i may see key j: (T, S), or (B, 1, T, S) with padding; None for
        the plain causal mask of the queries over themselves."""
        from_zero = cache is None or (
            not cache.fixed_shape and isinstance(start, int) and start == 0
        )
        if pad is None and from_zero:
            return None
        if cache is None:
            key_pos = positions
        elif cache.fixed_shape:
            # All positions: those not yet written are later than every query and
            # masked like the future.
            key_pos = torch.arange(self.config.max_seq_len, device=positions.device)
        else:
            assert isinstance(start, int)  # checked in forward
            key_pos = torch.arange(start + positions.shape[0], device=positions.device)
        allowed = key_pos[None, :] <= positions[:, None]  # (T, S)
        if pad is None:
            return allowed
        # Padding keys are hidden; every query still sees itself, so that a padding query
        # has at least one key (an all-masked row would give NaN, which spreads).
        not_padding = key_pos[None, None, :] >= pad[:, None, None]  # (B, 1, S)
        itself = key_pos[None, :] == positions[:, None]  # (T, S)
        return ((allowed & not_padding) | itself)[:, None]  # (B, 1, T, S)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
