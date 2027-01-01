"""Spatial resizing to an explicit size, compared with PyTorch and finite differences."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("align", [True, False])
@pytest.mark.parametrize("source,size", [
    ((3, 4), (7, 9)),
    ((5, 7), (2, 3)),
    ((3, 4), (3, 4)),
    ((1, 4), (7, 1)),
    ((3, 1), (1, 5)),
])
def test_resize_matches_torch(ops_backend, source, size, mode, align):
    from lunarlearn.core import Tensor, ops

    rng = np.random.default_rng(42)
    values = rng.normal(size=(2, 2, *source))
    upstream = rng.normal(size=(2, 2, *size))
    x = Tensor(values, requires_grad=True)
    actual = ops.upsample(x, size=size, mode=mode, align_corners=align)
    actual.backward(ops_backend.xp.asarray(upstream))

    ref = torch.tensor(values, requires_grad=True)
    expected = F.interpolate(ref, size=size, mode=mode, align_corners=align if mode == "bilinear" else None)
    expected.backward(torch.from_numpy(upstream))
    assert actual.device == x.device
    assert actual.dtype == x.grad.dtype == np.float64
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("mode,align", [("bilinear", True), ("bilinear", False), ("nearest", False)])
def test_resize_finite_differences(ops_backend, mode, align):
    from lunarlearn.core import ops

    def resize(x):
        return ops.upsample(x, size=(5, 2), mode=mode, align_corners=align)

    check_grad(resize, [np.arange(6).reshape(1, 1, 2, 3)])


@pytest.mark.parametrize("size", [3, (), (2,), (1, 2, 3), (0, 3), (1, -2), (2.0, 1), (True, 2), (2, np.True_)])
def test_invalid_size(ops_backend, size):
    from lunarlearn.core import Tensor, ops

    with pytest.raises(ValueError, match="size"):
        ops.upsample(Tensor.ones((1, 1, 2, 3)), size=size)


def test_size_excludes_scale_factor(ops_backend):
    from lunarlearn.core import Tensor, ops

    with pytest.raises(ValueError, match="scale_factor"):
        ops.upsample(Tensor.ones((1, 1, 2, 3)), size=(4, 6), scale_factor=2)


def test_resize_uses_forward_size(ops_backend):
    from lunarlearn.core import Tensor, ops

    x = Tensor.ones((1, 1, 2, 2), requires_grad=True, dtype=np.float32)
    size = [np.int64(3), np.int32(5)]
    out = ops.upsample(x, size=size, mode="nearest")
    size[:] = [2, 2]
    out.backward(ops_backend.xp.ones_like(out.data))
    assert out.shape == (1, 1, 3, 5)
    assert out.dtype == x.grad.dtype == np.float32
    # floor maps rows to [0, 0, 1] and columns to [0, 0, 0, 1, 1].
    np.testing.assert_array_equal(ops_backend.to_device(x.grad, "cpu"), [[[[6, 4], [3, 2]]]])


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_resize_autocast(lunar, gpu, mode):
    from lunarlearn.amp import amp

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
    x = lunar.Tensor(values, requires_grad=True)
    with amp.autocast():
        out = lunar.ops.upsample(x, size=(7, 9), mode=mode)
    out.backward(gpu.ones_like(out.data))

    ref = torch.tensor(values, requires_grad=True)
    expected = F.interpolate(ref, size=(7, 9), mode=mode, align_corners=True if mode == "bilinear" else None)
    expected.sum().backward()
    assert out.dtype == np.float16
    assert x.grad.dtype == np.float32
    assert_close_torch(out, expected, rtol=2**-10, atol=0)
    assert_close_torch(x.grad, ref.grad, rtol=2**-10, atol=0)


def test_nearest_half_gradient_sums_in_master_dtype(ops_backend):
    from lunarlearn.core import Tensor, ops

    # All 4096 outputs read the single input pixel, so its gradient is 4096,
    # exact in float16. A float16 running sum stops at 2048 because 2048 + 1
    # rounds back to 2048 (11 significant bits).
    x = Tensor.ones((1, 1, 1, 1), dtype=np.float16, requires_grad=True)
    out = ops.upsample(x, size=(1, 4096), mode="nearest")
    out.backward(ops_backend.xp.ones_like(out.data))
    assert x.grad.dtype == np.float16
    np.testing.assert_array_equal(ops_backend.to_device(x.grad, "cpu"), [[[[4096]]]])


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_resize_rejects_empty_spatial_axes(ops_backend, mode):
    from lunarlearn.core import Tensor, ops

    with pytest.raises(ValueError, match="empty"):
        ops.upsample(Tensor.ones((1, 1, 0, 3)), size=(2, 2), mode=mode)
