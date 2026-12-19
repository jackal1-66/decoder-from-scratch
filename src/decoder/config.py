"""Model configuration, shared by the PyTorch (``decoder``) and MLX (``decoder_mlx``) models.

It has no framework imports, so either implementation can use it without the other.
"""

import dataclasses
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    vocab_size: int = 256  # byte-level: every byte is a token
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2  # 3 query heads share each key/value head
    d_ff: int = 1024
    max_seq_len: int = 256
    rope_base: float = 10_000.0
    dropout: float = 0.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self) -> None:
        sizes = (
            "vocab_size",
            "d_model",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "d_ff",
            "max_seq_len",
        )
        for name in sizes:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.rope_base <= 0 or self.norm_eps <= 0:
            raise ValueError("rope_base and norm_eps must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE rotates pairs of dimensions: head_dim must be even")


def config_with(overrides: str, **fixed: float) -> Config:
    """``Config()`` with the fields of a JSON object replaced, e.g. ``'{"d_model": 128}'``;
    ``fixed`` fields (set by their own command-line options) may not appear in it."""
    try:
        raw = json.loads(overrides)
    except json.JSONDecodeError as err:
        raise ValueError(f"not JSON: {err}") from err
    if not isinstance(raw, dict):
        raise ValueError("must be a JSON object of Config fields")
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(raw.keys() - names)
    if unknown:
        raise ValueError(f"unknown Config fields {unknown}; known: {sorted(names)}")
    duplicate = sorted(raw.keys() & fixed.keys())
    if duplicate:
        raise ValueError(f"{duplicate} have their own options")
    return Config(**{**raw, **fixed})
