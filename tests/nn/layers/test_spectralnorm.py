"""SpectralNorm as a layer, including the first lazy call and nested state."""

from unittest.mock import patch

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import CheckpointBlock, Conv2D, Dense
from lunarlearn.nn.layers.spectralnorm import SpectralNorm
from lunarlearn.nn.normalization import SpectralNorm as SpectralParam
from tests.helpers import assert_close_torch, to_torch
from tests.nn.normalization.test_reparametrization import (
    _MODES,
    _check_iterations,
    _check_restore,
    _compare,
    _layer,
    _set_mode,
    _shapes,
)


@pytest.mark.parametrize("case", ["dense", "conv"])
@pytest.mark.parametrize("lazy", [True, False])
def test_one_forward(lunar, case, lazy):
    layer = Dense(64) if case == "dense" else _layer(case)
    shapes = _shapes(case)
    if not lazy:
        layer.initialize(shapes[0][1:])
    model = SpectralNorm(layer)
    with patch.object(layer, "forward", wraps=layer.forward) as forward, backend.no_grad():
        for count, shape in enumerate(shapes, 1):
            model(Tensor(np.random.randn(*shape)))
            assert forward.call_count == count
            assert isinstance(layer.W.normalization, SpectralParam)


@pytest.mark.parametrize("case", ["dense", "conv"])
def test_normalized_first_call(lunar, case):
    # One output makes the matrix rank one. The first power step is exact
    # regardless of the initial random vector, even on a lazy layer.
    layer = Dense(1) if case == "dense" else Conv2D(1, (2, 3))
    x = Tensor(np.random.randn(*_shapes(case)[0]))
    result = SpectralNorm(layer)(x)
    weight = to_torch(layer.W)
    weight = weight / weight.norm()
    bias = to_torch(layer.b).flatten()
    if case == "dense":
        expected = F.linear(to_torch(x), weight, bias)
    else:
        expected = F.conv2d(to_torch(x), weight[0], bias)
    assert_close_torch(result, expected)


@pytest.mark.parametrize("case", ["dense", "conv"])
def test_wrapped_layer_visible(lunar, case):
    layer = _layer(case).set_param("W", frozen=True, decay_exempt=True, lr_scale=0.25)
    model = SpectralNorm(layer)
    layer.initialize(_shapes(case)[0][1:])
    assert model.parameters() == [layer.W, layer.b]
    assert layer.W.frozen and layer.W.decay_exempt and layer.W.lr_scale == 0.25
    model.eval()
    assert not model.training and not layer.training
    state = model.state_dict()["layer"]
    assert not state["training"]
    for key in ("W", "b"):
        assert_close_torch(state[key]["master_data"], getattr(layer, key))
    model.train()
    assert model.training and layer.training


@pytest.mark.parametrize("case", ["dense", "conv"])
def test_wrapped_restore(lunar, case):
    _check_restore(lambda: SpectralNorm(_layer(case)), case)


def test_wrapped_power_iteration(lunar):
    layer = Dense(3)
    model = SpectralNorm(layer)
    with backend.no_grad():
        model(Tensor(np.ones((2, 4))))
    _check_iterations(model, layer)


@pytest.mark.parametrize("case", ["dense", pytest.param("conv", marks=pytest.mark.xfail(strict=True, reason="K-578"))])
@pytest.mark.parametrize("mode", _MODES[:2])
def test_wrapper_against_torch(lunar, monkeypatch, case, mode):
    _set_mode(mode, monkeypatch)
    layer = _layer(case)
    model = SpectralNorm(layer, n_power_iter=3)
    with backend.no_grad():
        model(Tensor(np.ones(_shapes(case)[0], dtype=backend.DTYPE)))
    _compare(model, layer, case, 3)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["dense", pytest.param("conv", marks=pytest.mark.xfail(strict=True, reason="K-578"))])
@pytest.mark.parametrize("mode", _MODES)
def test_wrapper_five_steps(lunar, monkeypatch, case, mode):
    _set_mode(mode, monkeypatch)
    layer = _layer(case)
    model = SpectralNorm(layer)
    with backend.no_grad():
        model(Tensor(np.ones(_shapes(case)[0], dtype=backend.DTYPE)))
    _compare(model, layer, case, 1, train=True, mixed=mode == "amp")


# Review F3.26N-C (D-076): the eager path binds the child for eval as well.
def test_wrapped_initialized_power_iteration(lunar):
    layer = Dense(3)
    layer.initialize((4,))
    model = SpectralNorm(layer)
    _check_iterations(model, layer)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.xfail(strict=True, reason="K-579")
def test_wrapper_initialize(lunar, checkpoint):
    layer = Dense(3)
    wrapper = SpectralNorm(layer)
    model = CheckpointBlock(wrapper) if checkpoint else wrapper
    x = Tensor(np.random.randn(2, 4), requires_grad=True)
    with patch.object(layer, "forward", wraps=layer.forward) as forward:
        model.initialize((4,))
        forward.assert_not_called()
        assert isinstance(layer.W.normalization, SpectralParam)
        assert model.output_shape == wrapper.output_shape == layer.output_shape == (3,)
        lazy = SpectralNorm(Dense(3))
        lazy.load_state_dict(wrapper.state_dict())
        result = model(x)
        forward.assert_called_once()
    expected = lazy(x)
    assert_close_torch(result, expected)
    assert lazy.output_shape == wrapper.output_shape == layer.output_shape == (3,)
    # Checkpointing updates u during recomputation.
    result.sum().backward()
    assert_close_torch(wrapper.u, lazy.u)


@pytest.mark.xfail(strict=True, reason="K-579")
def test_wrapper_output_shape(lunar):
    layer = _layer("conv")
    wrapper = SpectralNorm(layer)
    for shape in _shapes("conv"):
        y = wrapper(Tensor(np.ones(shape)))
        assert wrapper.output_shape == layer.output_shape == y.shape[1:]
