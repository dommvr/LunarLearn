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
    "fused",
    "amp",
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


@pytest.mark.gpu
def test_first_fused_call(lunar, gpu, fused_calls):
    # Only the first call finishes the lazy initialization, so it has its own code path.
    lunar.use_gpu(warmup=False)
    layer, x = _feed_forward()
    x.requires_grad = True
    results = []
    for enabled in (True, True, False):
        with lunar.custom_kernels(enabled):
            out = layer(x)
            grad, = lunar.autograd.grad((out * out).sum(), x)
        results.append([out.data.get(), grad.data.get()])
    assert len(fused_calls) == 4
    first, second, composite = results
    for a, b, c in zip(first, second, composite, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-14)
