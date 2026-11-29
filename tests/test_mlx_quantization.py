"""The model works with MLX quantisation (scripts/mlx_quantization.py measures the cost)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from decoder.config import Config
from decoder_mlx.model import Decoder, flat_parameters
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
