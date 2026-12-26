"""MaxPool1D and AveragePool1D on (N, C, L) against PyTorch: values and input gradients."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import AveragePool1D, Conv1D, Flatten, MaxPool1D
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch

_LAYERS = [MaxPool1D, AveragePool1D]


def _reference(cls, x, k, s, pad):
    maximum = cls is MaxPool1D
    if pad == "same":
        # k - 1 cells on both sides together, with the extra one on the right.
        left = (k - 1) // 2
        x = F.pad(x, (left, k - 1 - left), value=-np.inf if maximum else 0)
        pad = 0
    if maximum:
        return torch.nn.MaxPool1d(k, s, pad)(x)
    return torch.nn.AvgPool1d(k, s, pad, count_include_pad=True)(x)


def _check(cls, k, s, pad, shape, dtype=None):
    # Distinct negative integers: no ties, and a zero from the padding would win a maximum.
    rng = np.random.default_rng(34)
    values = -rng.permutation(np.arange(1, np.prod(shape) + 1)).reshape(shape)
    values = values.astype(dtype or backend.DTYPE)
    x, ref = Tensor(values, dtype=values.dtype, requires_grad=True), to_torch(values, requires_grad=True)
    layer = cls(k, s, padding=pad)
    out, expected = layer(x), _reference(cls, ref, k, s, pad)
    assert out.device == backend.get_device()
    assert out.dtype == values.dtype
    assert_close_torch(out, expected)
    assert layer.output_shape == tuple(expected.shape[1:])
    grad = rng.integers(-5, 6, size=expected.shape).astype(values.dtype)
    out.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    assert_close_torch(x.grad, ref.grad)
    assert_close_torch(x, values)


@pytest.mark.parametrize("cls", _LAYERS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("k,s,pad", [
    (1, 1, 0), (2, 2, 0), (3, 1, 0), (3, 2, 1), (4, 3, 2), (2, 5, 1),
    (2, 1, "same"), (3, 2, "same"), (4, 3, "same"),
])
def test_matches_torch(ops_backend, cls, dtype, k, s, pad):
    for shape in ((2, 3, 9), (1, 1, 5), (9, 2, 8)):
        _check(cls, k, s, pad, shape, dtype)


@pytest.mark.parametrize("cls", _LAYERS)
def test_same_length(lunar, cls):
    # ceil(L / s) outputs, also for a window longer than the input.
    for length, stride in ((7, 1), (7, 2), (8, 3), (2, 1)):
        layer = cls(4, stride, padding="same")
        assert layer(Tensor(np.ones((1, 2, length)))).shape == (1, 2, -(-length // stride))
        assert layer.padding == "same"


@pytest.mark.parametrize("cls", _LAYERS)
def test_finite_differences(ops_backend, cls):
    values = np.random.default_rng(0).permutation(24).reshape(2, 3, 4) / 7.0
    check_grad(cls(3, 1, padding=1), [values])


def test_ties_share_the_gradient(ops_backend):
    # Windows [2, 2, 1], [2, 1, 2], [1, 2, 2]: every one has two maxima, so each gets 1/2.
    # PyTorch would send the whole gradient to one of them.
    x = Tensor(backend.xp.asarray([[[2.0, 2.0, 1.0, 2.0, 2.0]]]), requires_grad=True)
    MaxPool1D(3, 1)(x).backward(backend.xp.asarray([[[1.0, 10.0, 100.0]]]))
    assert_close_torch(x.grad, np.array([[[0.5, 5.5, 0.0, 55.0, 50.0]]]))


def test_padding_in_the_average_and_the_maximum(ops_backend):
    x = Tensor(backend.xp.asarray([[[-3.0, -6.0, -9.0]]]))
    # Padded zeros count in the divisor 3: (0 - 3 - 6) / 3 at the left end.
    assert_close_torch(AveragePool1D(3, 1, padding=1)(x), np.array([[[-3.0, -6.0, -5.0]]]))
    # A maximum never comes from the padding.
    assert_close_torch(MaxPool1D(3, 1, padding=1)(x), np.array([[[-3.0, -3.0, -6.0]]]))


@pytest.mark.parametrize("cls", _LAYERS)
def test_one_layer_for_different_lengths(lunar, cls):
    layer = cls(2, 2)
    layer.initialize((3, 8))
    assert layer.output_shape == (3, 4)
    for shape in ((2, 3, 8), (1, 5, 7)):
        assert layer(Tensor(np.ones(shape))).shape == (shape[0], shape[1], shape[2] // 2)
        assert layer.output_shape == (shape[1], shape[2] // 2)


@pytest.mark.parametrize("cls", _LAYERS)
def test_sequential_with_conv(ops_backend, cls):
    values = np.random.default_rng(1).normal(size=(3, 2, 12))
    conv = Conv1D(4, 3, padding=1)
    model = Sequential(conv, cls(3, 2, padding=1), Flatten())
    x, ref = Tensor(values, requires_grad=True), to_torch(values, requires_grad=True)
    out = model(x)
    weight, bias = (to_torch(p.data, requires_grad=True) for p in (conv.W, conv.b))
    hidden = F.conv1d(ref, weight[0], bias.reshape(-1), padding=1)  # W has a leading group axis
    expected = _reference(cls, hidden, 3, 2, 1).flatten(1)
    assert_close_torch(out, expected)
    (out * out).sum().backward()
    (expected**2).sum().backward()
    for ours, theirs in ((x, ref), (conv.W, weight), (conv.b, bias)):
        assert_close_torch(ours.grad, theirs.grad)


@pytest.mark.parametrize("cls", _LAYERS)
def test_state_dict(lunar, cls):
    def build():
        return Sequential(Conv1D(4, 3), cls(2, 2))

    x = Tensor(np.random.default_rng(1).normal(size=(3, 2, 12)))
    model, other = build(), build()
    expected = model(x).numpy()
    assert list(cls(2, 2).parameters()) == []
    other(x)
    assert not np.allclose(other(x).numpy(), expected)
    other.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(other(x).numpy(), expected)


@pytest.mark.parametrize("cls", _LAYERS)
@pytest.mark.parametrize("kwargs", [
    {"pool_size": 0}, {"pool_size": True}, {"pool_size": (2,)}, {"strides": 0}, {"strides": 1.5},
    {"padding": -1}, {"padding": 2}, {"padding": "valid"}, {"padding": True},
], ids=str)
def test_invalid_options(lunar, cls, kwargs):
    (name, value), = kwargs.items()
    with pytest.raises(ValueError, match=name) as error:
        cls(**{"pool_size": 3, "strides": 2, **kwargs})
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("cls", _LAYERS)
def test_invalid_inputs(lunar, cls):
    for shape in ((2, 8), (2, 3, 8, 8)):
        with pytest.raises(ValueError, match="N, C, L"):
            cls(2, 2)(Tensor(np.ones(shape)))
    with pytest.raises(ValueError):
        cls(4, 1)(Tensor(np.ones((1, 1, 3))))
    with pytest.raises(ValueError, match="input_shape"):
        cls(2, 2).initialize(None)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _LAYERS)
def test_half_precision(lunar, gpu, monkeypatch, cls):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = -np.random.default_rng(3).permutation(28).reshape(2, 1, 14).astype(np.float16)
    x = Tensor(values, dtype="float16")
    with amp.autocast():
        out = cls(4, 2, padding=1)(x)
    expected = _reference(cls, to_torch(values.astype(np.float32)), 4, 2, 1)
    np.testing.assert_allclose(out.numpy(), expected.numpy(), rtol=2e-3)
