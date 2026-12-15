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
    pytest.param(MaxPool2D, marks=pytest.mark.xfail(strict=True, reason="K-291")),  # then K-357
    pytest.param(AveragePool2D, marks=pytest.mark.xfail(strict=True, reason="K-357")),
])
@pytest.mark.parametrize("kernel", [2, 3])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_pool_windows(ops_backend, cls, kernel, stride):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    _check(cls(kernel, stride), (2, 3, 6, 8))


@pytest.mark.parametrize("cls", [
    pytest.param(MaxPool2D, marks=pytest.mark.xfail(strict=True, reason="K-291")),  # then K-358
    AveragePool2D,
])
def test_pool_negative_border(ops_backend, cls):
    _check(cls(3, 1, padding=1), (2, 1, 4, 7))


@pytest.mark.parametrize("cls", [
    pytest.param(MaxPool2D, marks=pytest.mark.xfail(strict=True, reason="K-291")),  # then K-356, K-358
    pytest.param(AveragePool2D, marks=pytest.mark.xfail(strict=True, reason="K-356")),
])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_pool_same(ops_backend, cls, stride):
    layer = cls(4, stride, padding="same")
    for h, w in [(5, 8), (9, 4)]:
        _check(layer, (2, 1, h, w))
        assert layer.padding == "same"
        assert layer.output_shape == (1, -(-h // stride), -(-w // stride))


@pytest.mark.xfail(strict=True, reason="K-355")
@pytest.mark.parametrize("cls", [MaxPool2D, AveragePool2D])
def test_pool_reuses_layer(lunar, cls):
    layer = cls(2, 2)
    layer.initialize((1, 6, 8))
    assert layer.output_shape == (1, 3, 4)
    _check(layer, (2, 1, 6, 8))
    _check(layer, (1, 1, 4, 10))
    assert layer.output_shape == (1, 2, 5)


@pytest.mark.xfail(strict=True, reason="K-434")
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


@pytest.mark.xfail(strict=True, reason="K-355")
def test_global_average_reuses_layer(lunar):
    layer = GlobalAveragePool2D()
    layer.initialize((3, 6, 8))
    _check(layer, (1, 4, 1, 5))
    assert layer.output_shape == (4,)


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-291")  # then K-358
def test_max_pool_half(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    with amp.autocast():
        _check(MaxPool2D(3, 2, padding=1), (2, 1, 5, 7), np.float16)


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-291")  # then K-357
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
