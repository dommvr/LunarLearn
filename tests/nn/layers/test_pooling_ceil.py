"""ceil_mode of the four pooling layers against PyTorch: values, input gradients and shapes."""

import inspect

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import AveragePool1D, AveragePool2D, MaxPool1D, MaxPool2D
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch

LAYERS = [MaxPool1D, AveragePool1D, MaxPool2D, AveragePool2D]
TORCH = {
    MaxPool1D: F.max_pool1d, AveragePool1D: F.avg_pool1d,
    MaxPool2D: F.max_pool2d, AveragePool2D: F.avg_pool2d,
}
# Window, stride and padding. A stride above the window leaves gaps between windows.
GEOMETRY = [
    (k, s, p) for k in (1, 2, 3, 5) for s in (1, 2, 3, 4) for p in range(k // 2 + 1)
]


def _is_1d(cls):
    return cls in (MaxPool1D, AveragePool1D)


def _shape(cls, n, other=6):
    # The two axes of an image differ, so only one of them may have a partial window.
    return (2, 3, n) if _is_1d(cls) else (2, 3, n, other)


def _outputs(n, k, s, p):
    """Count windows by the definition: starts -p, s - p, ... inside the input or left padding."""
    count = 0
    while True:
        start = count * s - p
        if start >= n:
            return count
        count += 1
        if start + k >= n + p:
            return count  # This window already reaches the end of the right padding.


def _check(cls, k, s, p, shape, dtype=None, layer=None):
    # Distinct negative integers: no ties, and a zero from outside would win a maximum.
    rng = np.random.default_rng(34)
    values = -rng.permutation(np.arange(1, np.prod(shape) + 1)).reshape(shape)
    values = values.astype(dtype or backend.DTYPE)
    x, ref = Tensor(values, dtype=values.dtype, requires_grad=True), to_torch(values, requires_grad=True)
    layer = cls(k, s, padding=p, ceil_mode=True) if layer is None else layer
    out, expected = layer(x), TORCH[cls](ref, k, s, p, ceil_mode=True)
    assert out.device == backend.get_device()
    assert out.dtype == values.dtype
    assert_close_torch(out, expected)
    assert layer.output_shape == tuple(expected.shape[1:])
    grad = rng.integers(-5, 6, size=expected.shape).astype(values.dtype)
    out.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("ops_backend, cls", [
    ("cpu", MaxPool1D),
    pytest.param("cpu", AveragePool1D, marks=pytest.mark.slow),
    pytest.param("cpu", MaxPool2D, marks=pytest.mark.slow),
    pytest.param("cpu", AveragePool2D, marks=pytest.mark.slow),
    *(pytest.param("gpu", cls, marks=pytest.mark.gpu) for cls in LAYERS),
], indirect=["ops_backend"])
def test_matches_torch(ops_backend, cls):
    checked = partial = dropped = 0
    for k, s, p in GEOMETRY:
        for n in range(1, 10):
            outputs = _outputs(n, k, s, p)
            if n + 2 * p <= k - s:
                continue  # ceil((n + 2p - k) / s) + 1 < 1: torch raises an error.
            _check(cls, k, s, p, _shape(cls, n))
            checked += 1
            partial += (outputs - 1) * s + k > n + 2 * p
            # Rounding up alone would add a window that starts in the right padding.
            dropped += -((k - n - 2 * p) // s) + 1 > outputs
    assert checked > 200 and partial > 50 and dropped > 5


@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dtypes(ops_backend, cls, dtype):
    _check(cls, 3, 2, 1, _shape(cls, 6, 9), dtype)


@pytest.mark.parametrize("cls", LAYERS)
def test_known_values(ops_backend, cls):
    # 1..6 with k = 3, s = 2, p = 1. The last window holds 6, one padded cell and one cell beyond it.
    row = np.arange(1.0, 7.0)
    expected = np.array([2.0, 4.0, 6.0, 6.0])
    if cls in (AveragePool1D, AveragePool2D):
        expected = np.array([1.0, 3.0, 5.0, 3.0])  # (0 + 1 + 2) / 3, ..., (6 + 0) / 2
    layer = cls(3, 2, padding=1, ceil_mode=True)
    if _is_1d(cls):
        out = layer(Tensor(backend.xp.asarray(row[None, None])))
        assert layer.pad == ((1, 2),)
        assert_close_torch(out, expected[None, None])
    else:
        # The mean and the maximum of a product of positive numbers i * j are products as well.
        out = layer(Tensor(backend.xp.asarray(np.outer(row, row)[None, None])))
        assert layer.pad == ((1, 2), (1, 2))
        assert_close_torch(out, np.outer(expected, expected)[None, None])


@pytest.mark.parametrize("cls", LAYERS)
def test_window_in_right_padding_is_dropped(lunar, cls):
    # n = 3, k = 2, s = 2, p = 1: ceil(3 / 2) + 1 = 3 windows, but the third would start at 3 = n.
    layer = cls(2, 2, padding=1, ceil_mode=True)
    layer.initialize(_shape(cls, 3, 3)[1:])
    assert layer.output_shape == _shape(cls, 2, 2)[1:]


@pytest.mark.parametrize("cls", LAYERS)
def test_window_longer_than_input(ops_backend, cls):
    # One partial window. Without ceil_mode there is no output at all.
    _check(cls, 3, 2, 0, _shape(cls, 2, 2))
    with pytest.raises(ValueError):
        cls(3, 2)(Tensor(np.ones(_shape(cls, 2, 2))))
    # ceil((1 - 3) / 2) + 1 = 0 windows.
    with pytest.raises(ValueError):
        cls(3, 2, ceil_mode=True)(Tensor(np.ones(_shape(cls, 1, 1))))


@pytest.mark.parametrize("cls", LAYERS)
def test_finite_differences(ops_backend, cls):
    shape = _shape(cls, 4, 4)
    values = np.random.default_rng(0).permutation(np.prod(shape)).reshape(shape) / 7.0
    check_grad(cls(3, 2, padding=1, ceil_mode=True), [values])


@pytest.mark.parametrize("cls", [MaxPool1D, MaxPool2D])
def test_ties_share_the_gradient(ops_backend, cls):
    # Windows [0, 1, 2] and [2, 3]: only real cells of the partial window take part.
    shape = _shape(cls, 4, 4)
    x = Tensor(backend.xp.full(shape, -3.0), requires_grad=True)
    cls(3, 2, ceil_mode=True)(x).sum().backward()
    share = np.array([1 / 3, 1 / 3, 1 / 3 + 1 / 2, 1 / 2])
    expected = share if _is_1d(cls) else np.outer(share, share)
    assert_close_torch(x.grad, np.broadcast_to(expected, shape))


@pytest.mark.parametrize("cls", LAYERS)
def test_reuses_layer(lunar, cls):
    layer = cls(3, 2, ceil_mode=True)
    for n in (4, 5, 8, 7):
        _check(cls, 3, 2, 0, _shape(cls, n), layer=layer)


@pytest.mark.parametrize("cls", LAYERS)
def test_default_is_floor(lunar, cls):
    assert inspect.signature(cls).parameters["ceil_mode"].default is False
    x = Tensor(np.random.default_rng(1).normal(size=_shape(cls, 6)))
    default, explicit = cls(3, 2), cls(3, 2, ceil_mode=False)
    np.testing.assert_array_equal(default(x).data, explicit(x).data)
    assert default.output_shape == explicit.output_shape == _shape(cls, 2, 2)[1:]


@pytest.mark.parametrize("cls", LAYERS)
def test_invalid_options(lunar, cls):
    with pytest.raises(ValueError, match="same.*ceil_mode|ceil_mode.*same"):
        cls(3, 2, padding="same", ceil_mode=True)
    cls(3, 2, padding="same", ceil_mode=False)
    for value in (1, None, "True"):
        with pytest.raises(ValueError, match="ceil_mode") as error:
            cls(3, 2, ceil_mode=value)
        assert repr(value) in str(error.value)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", LAYERS)
def test_half_precision(lunar, gpu, monkeypatch, cls):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    shape = _shape(cls, 6, 4)
    values = -np.random.default_rng(3).permutation(np.prod(shape)).reshape(shape).astype(np.float16)
    x = Tensor(values, dtype="float16")
    with amp.autocast():
        full = cls(3, 2, padding=1)(x)
        out = cls(3, 2, padding=1, ceil_mode=True)(x)
    assert out.dtype == full.dtype
    expected = TORCH[cls](to_torch(values.astype(np.float32)), 3, 2, 1, ceil_mode=True)
    np.testing.assert_allclose(out.numpy(), expected.numpy(), rtol=2e-3)
