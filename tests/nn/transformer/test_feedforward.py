"""Lazy initialization state of FeedForward with and without the fused SwiGLU kernel."""

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import kernels
from lunarlearn.nn.layers import BaseLayer
from lunarlearn.nn.transformer import FeedForward
from lunarlearn.train.models.nlp import LLaMA


def _feed_forward():
    return FeedForward(7, 3, "swiglu", keep_prob=1), Tensor(np.random.randn(2, 5, 4))


def _llama():
    model = LLaMA(vocab_size=11, d_model=8, n_heads=2, n_kv_heads=2, n_layers=2, ff_dim=13, max_len=6)
    return model, Tensor(np.random.randint(11, size=(2, 6)), dtype=np.int64)


def _states(model):
    """Map each layer path to the state that lazy initialization leaves behind."""
    return {
        path: (type(layer).__name__, layer._awaiting_initialization(), layer.is_initialized(), layer.output_shape)
        for path, layer in model.named_modules() if isinstance(layer, BaseLayer)
    }


@pytest.fixture
def fused_calls(monkeypatch):
    """Record the calls of the fused SwiGLU kernel."""
    calls = []

    def swiglu(*args, call=kernels.swiglu):
        calls.append(args)
        return call(*args)

    monkeypatch.setattr(kernels, "swiglu", swiglu)
    return calls


@pytest.mark.parametrize("build", [_feed_forward, _llama])
def test_forward_initializes_every_layer(lunar, build):
    model, x = build()
    model(x)
    states = _states(model)
    assert any(name == "Activation" for name, *_ in states.values())
    assert not any(awaiting for _, awaiting, *_ in states.values())


@pytest.mark.gpu
@pytest.mark.parametrize("build", [_feed_forward, _llama])
@pytest.mark.parametrize("kind", [
    "composite",
    pytest.param("fused", marks=pytest.mark.xfail(strict=True, reason="K-1052")),
    pytest.param("amp", marks=pytest.mark.xfail(strict=True, reason="K-1052")),
])
def test_layer_states_match_cpu(lunar, gpu, monkeypatch, fused_calls, build, kind):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    model, x = build()
    model(x)
    expected = _states(model)
    assert not fused_calls

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(kind == "amp")
    model, x = build()
    with lunar.custom_kernels(kind != "composite"), amp.autocast(enabled=kind == "amp"):
        model(x)
    assert bool(fused_calls) == (kind != "composite")
    assert _states(model) == expected
