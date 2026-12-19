"""The model works with MLX quantisation (scripts/mlx_quantization.py measures the cost)."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import decoder_mlx.sampling as sampling
from decoder.config import Config
from decoder_mlx.model import Decoder, KVCache, flat_parameters
from decoder_mlx.sampling import generate


@pytest.mark.parametrize(("bits", "tolerance"), [(8, 0.02), (4, 0.3)])
def test_quantised_model_stays_close_to_float32(
    mlx_model: Decoder, config: Config, bits: int, tolerance: float
) -> None:
    tokens = mx.random.randint(0, config.vocab_size, (2, 16), key=mx.random.key(0))
    expected = mlx_model(tokens)
    nn.quantize(mlx_model, group_size=32, bits=bits)
    names = flat_parameters(mlx_model.parameters()).keys()
    # Every linear layer and the embedding, which is also the tied output head.
    assert "embed.scales" in names and "blocks.0.attn.wq.scales" in names
    # Measured on this model: 0.36% (8 bits) and 6.3% (4 bits) of the largest logit.
    difference = float(np.array(mx.abs(mlx_model(tokens) - expected).max()))
    assert difference <= tolerance * float(np.array(mx.abs(expected).max()))


def test_quantised_model_generates_with_and_without_compilation(
    mlx_model: Decoder, config: Config
) -> None:
    nn.quantize(mlx_model, group_size=32, bits=4)
    prompt = mx.random.randint(0, config.vocab_size, (2, 5), key=mx.random.key(1))
    cached = generate(mlx_model, prompt, 12, 0.0)
    assert mx.array_equal(cached, generate(mlx_model, prompt, 12, 0.0, use_cache=False)).item()
    assert mx.array_equal(cached, generate(mlx_model, prompt, 12, 0.0, compiled=True)).item()


def test_generation_caches_floats_after_quantisation(
    mlx_model: Decoder, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A random model hardly depends on its cached keys, so comparing tokens alone would
    # miss a cache in the packed weights' integer dtype; check the dtype directly.
    dtypes = []

    class RecordingCache(KVCache):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            dtypes.append(self.k[0].dtype)

    monkeypatch.setattr(sampling, "KVCache", RecordingCache)
    nn.quantize(mlx_model, group_size=32, bits=8)
    prompt = mx.zeros((1, 3), dtype=mx.int32)
    generate(mlx_model, prompt, 2, 0.0)
    assert dtypes == [mx.float32]
