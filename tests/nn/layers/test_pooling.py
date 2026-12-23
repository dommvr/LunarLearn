"""Spatial pooling values and input gradients against PyTorch on CPU."""

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import AveragePool2D, Conv2D, Dense, GlobalAveragePool2D, MaxPool2D
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("argument", ["pool_size", "strides", "padding"])
def test_pool_bool_options(lunar, cls, argument):
    with pytest.raises(ValueError) as exc:
        cls(**{"pool_size": 3, "strides": 2, argument: True})
    assert argument in str(exc.value) and "True" in str(exc.value)


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("argument", ["pool_size", "strides", "padding"])
def test_pool_numpy_options(lunar, cls, argument):
    options = dict(pool_size=3, strides=2, padding=1)
    x = Tensor(np.arange(35.0).reshape(1, 1, 5, 7))
    expected = cls(**options)(x)
    options[argument] = np.int64(options[argument])
    np.testing.assert_array_equal(cls(**options)(x).data, expected.data)


def _check(layer, shape, dtype=None):
    # Unique negative integers keep maxima unambiguous even in float16.
    rng = np.random.default_rng(34)
    values = -rng.permutation(np.arange(1, np.prod(shape) + 1)).reshape(shape)
    values = values.astype(dtype or backend.DTYPE)
    x = Tensor(values, dtype=values.dtype, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    if isinstance(layer, GlobalAveragePool2D):
        expected = F.adaptive_avg_pool2d(ref, 1).flatten(1)
    else:
        k, s, pad = layer.pool_size, layer.strides, layer.padding
        maximum = isinstance(layer, MaxPool2D)
        source = ref
        if pad == "same":
            left = (k - 1) // 2
            source = F.pad(ref, (left, k - 1 - left) * 2, value=-np.inf if maximum else 0)
            pad = 0
        if maximum:
            expected = F.max_pool2d(source, k, s, pad)
        else:
            expected = F.avg_pool2d(source, k, s, pad, count_include_pad=True)

    out = layer(x)
    assert out.device == backend.get_device()
    assert out.dtype == values.dtype
    assert_close_torch(out, expected)
    grad = rng.integers(-5, 6, size=expected.shape).astype(values.dtype)
    expected.backward(to_torch(grad))
    out.backward(backend.xp.asarray(grad))
    assert isinstance(x.grad, backend.xp.ndarray)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("cls", [
    pytest.param(MaxPool2D),
    pytest.param(AveragePool2D),
])
@pytest.mark.parametrize("kernel", [2, 3])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_pool_windows(ops_backend, cls, kernel, stride):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    _check(cls(kernel, stride), (2, 3, 6, 8))


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("samples", [1, 7, 8, 9, 20])
def test_pool_batch_sizes(ops_backend, cls, samples):
    # Windows that neither overlap nor use padding, as in most CNNs.
    for dtype in ("float32", "float64"):
        _check(cls(2, 2), (samples, 3, 8, 6), dtype)


@pytest.mark.parametrize("cls", [
    pytest.param(MaxPool2D),
    AveragePool2D,
])
def test_pool_negative_border(ops_backend, cls):
    _check(cls(3, 1, padding=1), (2, 1, 4, 7))


def _tie_shares(height, width, kernel, stride, pad):
    # On constant input every real cell of a window is a maximum, so a window
    # passes 1/m of its gradient to each of its m real cells. Padded cells hold -inf.
    share = np.zeros((height, width))
    for i in range(0, height + 2 * pad - kernel + 1, stride):
        for j in range(0, width + 2 * pad - kernel + 1, stride):
            rows = slice(max(i - pad, 0), min(i - pad + kernel, height))
            cols = slice(max(j - pad, 0), min(j - pad + kernel, width))
            share[rows, cols] += 1 / share[rows, cols].size
    return share


@pytest.mark.parametrize("kernel,stride,pad", [(2, 2, 0), (3, 1, 0), (3, 2, 1)])
def test_max_pool_ties_share_gradient(ops_backend, kernel, stride, pad):
    # The docstring promises an equal split. PyTorch sends it to one maximum instead.
    x = Tensor(backend.xp.full((1, 2, 4, 5), -3.0), requires_grad=True)
    MaxPool2D(kernel, stride, padding=pad)(x).sum().backward()
    expected = np.broadcast_to(_tie_shares(4, 5, kernel, stride, pad), x.shape)
    assert_close_torch(x.grad, expected)


@pytest.mark.parametrize("cls", [
    pytest.param(MaxPool2D),
    pytest.param(AveragePool2D),
])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_pool_same(ops_backend, cls, stride):
    layer = cls(4, stride, padding="same")
    for h, w in [(5, 8), (9, 4)]:
        _check(layer, (2, 1, h, w))
        assert layer.padding == "same"
        assert layer.output_shape == (1, -(-h // stride), -(-w // stride))


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
def test_pool_reuses_layer(lunar, cls):
    layer = cls(2, 2)
    layer.initialize((1, 6, 8))
    assert layer.output_shape == (1, 3, 4)
    _check(layer, (2, 1, 6, 8))
    _check(layer, (1, 1, 4, 10))
    assert layer.output_shape == (1, 2, 5)


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("kernel", [2, 3])
def test_pool_rejects_excess_padding(lunar, cls, kernel):
    with pytest.raises(ValueError, match="padding"):
        cls(kernel, 1, padding=2)


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("args", [(0, 1), (2, 0), (2, 1, -1), (2, 1, "invalid")])
def test_pool_invalid_options(lunar, cls, args):
    with pytest.raises(ValueError):
        cls(*args)


def test_global_average(ops_backend):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    layer = GlobalAveragePool2D()
    _check(layer, (2, 3, 6, 8))
    _check(layer, (1, 4, 1, 5))


def test_global_average_reuses_layer(lunar):
    layer = GlobalAveragePool2D()
    layer.initialize((3, 6, 8))
    _check(layer, (1, 4, 1, 5))
    assert layer.output_shape == (4,)


@pytest.mark.gpu
def test_max_pool_half(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    with amp.autocast():
        _check(MaxPool2D(3, 2, padding=1), (2, 1, 5, 7), np.float16)


@pytest.mark.slow
def test_pool_overfits_one_batch(lunar):
    model = Sequential(Conv2D(8, 3), MaxPool2D(2, 2), Conv2D(8, 3), GlobalAveragePool2D(), Dense(3))
    optimizer = SGD(learning_rate=0.05)
    loss = CrossEntropy()
    x = Tensor(np.random.default_rng(34).normal(size=(9, 2, 8, 8)))
    y = Tensor(np.arange(9) % 3, dtype="int64")
    for _ in range(100):
        model.zero_grad()
        loss(model(x), y).backward()
        optimizer.step(model.parameters())
    logits = model(x)
    assert loss(logits, y).item() < 0.05
    np.testing.assert_array_equal(logits.data.argmax(axis=1), y.data)


@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
@pytest.mark.parametrize("argument, value", [
    ("pool_size", True), ("pool_size", (2, 2)), ("strides", 0), ("padding", -1), ("padding", "valid"),
])
def test_pool_message(lunar, cls, argument, value):
    with pytest.raises(ValueError) as error:
        cls(**{"pool_size": 3, "strides": 2, argument: value})
    message = str(error.value)
    assert argument in message
    if value == "valid":
        assert "same" in message
    else:
        assert f"got {value}" in message
