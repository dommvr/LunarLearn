"""Precision of scatter sums into float16 buffers (K-645, D-137).

Equal contributions make every case independent of the summation order, which
is not deterministic for atomic additions on the GPU.
"""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import _as_numpy

# In float16, 2048 + 1 rounds back to 2048, so 4096 ones never add up to 4096.
MANY = 4096
# The smallest float16 above 1. For some counts (6, 7, 12-15, 24-31, ...) rounding
# every partial sum gives a different result than rounding the exact sum once.
STEP = 1 + 2**-10

SLICE_IDS = np.concatenate([np.full(MANY // 2, 1), [0, 2, 2], np.full(MANY // 2, 1)])
GATHER_IDS = np.stack([SLICE_IDS, np.full_like(SLICE_IDS, 3)], axis=1)


def gather(dim, index):
    return lambda ops, x: ops.gather(x, dim, index)


def pad(widths, mode):
    return lambda ops, x: ops.pad(x, widths, mode=mode)


# name: (input shape, operation, the same mapping of a NumPy array, upstream value)
OPS = {
    "slice": ((4, 8), lambda ops, x: x[SLICE_IDS], lambda a: a[SLICE_IDS], 1),
    "slice_pair": (
        (4, 8),
        lambda ops, x: x[SLICE_IDS, SLICE_IDS + 1],
        lambda a: a[SLICE_IDS, SLICE_IDS + 1],
        1,
    ),
    "gather_axis0": (
        (4, 2), gather(0, GATHER_IDS), lambda a: np.take_along_axis(a, GATHER_IDS, 0), 1,
    ),
    "gather_flat": ((2, 2), gather(None, SLICE_IDS), lambda a: a.reshape(-1)[SLICE_IDS], 1),
    "repeat": (
        (2, 3),
        lambda ops, x: ops.repeat(x, [MANY, 2], axis=0),
        lambda a: np.repeat(a, [MANY, 2], axis=0),
        1,
    ),
    "repeat_flat": (
        (2, 2), lambda ops, x: ops.repeat(x, MANY), lambda a: np.repeat(a, MANY), 1,
    ),
    "pad_edge": (
        (2, 3),
        pad(((0, 0), (MANY, 1)), "edge"),
        lambda a: np.pad(a, ((0, 0), (MANY, 1)), mode="edge"),
        1,
    ),
    **{
        f"pad_{mode}": (
            (2, 3),
            pad(((0, 0), widths), mode),
            lambda a, widths=widths, mode=mode: np.pad(a, ((0, 0), widths), mode=mode),
            STEP,
        )
        for mode, widths in (("reflect", (12, 9)), ("symmetric", (20, 20)), ("wrap", (20, 20)))
    },
}

# name: (kernel, stride, dilation, padding, grid, groups). No padding means col2im.
FOLDS = {
    "1d": ((9,), 1, 1, None, (12,), 1),
    "1d_grouped": ((9,), 1, 1, None, (12,), 2),
    "2d": ((4, 3), 1, 1, None, (5, 6), 1),
    "2d_dilated": ((4, 3), 1, 2, None, (9, 8), 1),
    "3d": ((3, 2, 3), 1, 1, None, (4, 3, 4), 1),
    "transpose1d": ((9,), 1, 1, 2, (12,), 1),
    "transpose1d_grouped": ((9,), 1, 1, 2, (12,), 2),
    "transpose2d": ((5, 6), 2, 1, 1, (6, 7), 1),
    "transpose3d": ((3, 3, 3), 1, 1, 1, (4, 4, 4), 1),
}


def scatter_reference(positions, size, value, dtype):
    """Sum one value per position with torch, sequentially in the given dtype."""
    source = torch.full((positions.size,), value, dtype=dtype)
    index = torch.from_numpy(np.ascontiguousarray(positions).reshape(-1))
    return torch.zeros(size, dtype=dtype).index_add_(0, index, source).numpy()


def run_op(lunar, backend, name, dtype, value):
    """Return the input gradient of one operation and its source positions."""
    shape, operation, mapping, _ = OPS[name]
    x = lunar.Tensor(np.zeros(shape), dtype=dtype, requires_grad=True)
    out = operation(lunar.ops, x)
    out.backward(backend.xp.full(out.shape, value, dtype=dtype))
    assert x.grad.dtype == dtype
    assert x.grad.shape == shape
    return _as_numpy(x.grad), mapping(np.arange(x.size).reshape(shape))


def run_fold(lunar, backend, name, dtype, value):
    """Fold constant columns and return the image and its window configuration."""
    kernel, stride, dilation, padding, grid, groups = FOLDS[name]
    batch, channels = 2, 2
    crop = padding or 0
    spatial = tuple(
        (n - 1) * stride + dilation * (k - 1) + 1 - 2 * crop
        for n, k in zip(grid, kernel, strict=True)
    )
    target = (batch, channels, *spatial)
    columns = backend.xp.full(
        (channels * int(np.prod(kernel)), int(np.prod(grid)) * batch), value, dtype=dtype
    )
    columns = lunar.Tensor(columns, dtype=dtype)
    if padding is None:
        out = lunar.ops.col2im(columns, target, kernel, stride, dilation, groups)
    else:
        out = lunar.ops.col2im_transpose_gather(
            columns, (batch, channels, *grid), kernel, stride, target, padding, dilation, groups
        )
    assert out.data.dtype == dtype
    assert out.shape == target
    return out.numpy()


def fold_counts(name):
    """Count the windows covering each pixel: a transposed convolution of ones."""
    kernel, stride, dilation, padding, grid, _ = FOLDS[name]
    convolution = getattr(torch.nn.functional, f"conv_transpose{len(kernel)}d")
    ones = torch.ones((1, 1, *grid), dtype=torch.float64)
    weight = torch.ones((1, 1, *kernel), dtype=torch.float64)
    counts = convolution(ones, weight, stride=stride, dilation=dilation, padding=padding or 0)
    return np.broadcast_to(counts.round().long().numpy(), (2, 2, *counts.shape[2:]))


def sequential_sums(counts, value, dtype):
    """Add `value` count times per pixel in the given dtype."""
    steps = torch.full((int(counts.max()),), value, dtype=dtype)
    sums = [torch.zeros((), dtype=dtype)]
    for step in steps:
        sums.append(sums[-1] + step)
    return torch.stack(sums).numpy()[counts]


@pytest.mark.xfail(strict=True, reason="K-645")
@pytest.mark.parametrize("name", OPS)
def test_half_gradient_rounds_the_scatter_sum_once(lunar, ops_backend, name):
    shape, *_, value = OPS[name]
    grad, positions = run_op(lunar, ops_backend, name, np.float16, value)
    exact = scatter_reference(positions, grad.size, value, torch.float64)
    np.testing.assert_array_equal(grad, exact.astype(np.float16).reshape(shape))


@pytest.mark.xfail(strict=True, reason="K-645")
def test_half_embedding_row_counts_every_repetition(lunar, ops_backend):
    grad, _ = run_op(lunar, ops_backend, "slice", np.float16, 1)
    np.testing.assert_array_equal(grad, np.array([[1], [MANY], [2], [0]]) * np.ones((1, 8)))


@pytest.mark.xfail(strict=True, reason="K-645")
def test_half_pad_rounds_once_after_all_axes(lunar, ops_backend):
    # 5 * 10 copies: rounding between the axes gives 50.03 instead of 50.06.
    widths = ((4, 0), (9, 0))
    x = lunar.Tensor(np.zeros((1, 1)), dtype=np.float16, requires_grad=True)
    out = lunar.ops.pad(x, widths, mode="edge")
    out.backward(ops_backend.xp.full(out.shape, STEP, dtype=np.float16))
    assert x.grad.dtype == np.float16
    assert x.grad.item() == np.float16(5 * 10 * STEP)


@pytest.mark.xfail(strict=True, reason="K-645")
def test_half_partial_sum_may_exceed_the_float16_range(lunar):
    # Partial sums reach 120000 > 65504, but the total 30000 is representable.
    x = lunar.Tensor(np.zeros(2), dtype=np.float16, requires_grad=True)
    upstream = np.array([30000] * 4 + [-30000] * 3, dtype=np.float16)
    x[np.ones(7, dtype=np.int64)].backward(upstream)
    np.testing.assert_array_equal(x.grad, np.array([0, 30000], dtype=np.float16))


@pytest.mark.xfail(strict=True, reason="K-645")
@pytest.mark.parametrize("name", FOLDS)
def test_half_fold_rounds_overlapping_windows_once(lunar, ops_backend, name):
    image = run_fold(lunar, ops_backend, name, np.float16, STEP)
    np.testing.assert_array_equal(image, (fold_counts(name) * STEP).astype(np.float16))


@pytest.mark.xfail(strict=True, reason="K-645")
@pytest.mark.parametrize("align_corners", [False, True])
def test_half_bilinear_gradient_rounds_the_scatter_sum_once(lunar, ops_backend, align_corners):
    from lunarlearn.core.tensor.utils import _linear_resize

    # Two source pixels share 8192 outputs, so each one collects weights with the sum 4096.
    upstream = ops_backend.xp.ones((1, 1, 1, 2 * MANY), dtype=np.float16)
    grad = _linear_resize(upstream, 3, 2, MANY, align_corners, backward=True)
    assert grad.dtype == np.float16

    image = torch.zeros((1, 1, 1, 2), dtype=torch.float64, requires_grad=True)
    torch.nn.functional.interpolate(
        image, size=(1, 2 * MANY), mode="bilinear", align_corners=align_corners
    ).sum().backward()
    np.testing.assert_allclose(_as_numpy(grad), image.grad.numpy(), rtol=2**-11, atol=0)


@pytest.mark.parametrize("master", ["float32", "float64"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", OPS)
def test_full_precision_gradient_sums_in_its_own_dtype(lunar, ops_backend, name, dtype, master):
    # The rounding of each step identifies the dtype of the sum, whatever the backend default is.
    lunar.set_dtype(master)
    value = 1 + float(np.finfo(dtype).eps)
    grad, positions = run_op(lunar, ops_backend, name, np.dtype(dtype), value)
    expected = scatter_reference(positions, grad.size, value, getattr(torch, dtype))
    np.testing.assert_array_equal(grad, expected.reshape(grad.shape))


@pytest.mark.parametrize("master", ["float32", "float64"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", FOLDS)
def test_full_precision_fold_sums_in_its_own_dtype(lunar, ops_backend, name, dtype, master):
    lunar.set_dtype(master)
    value = 1 + float(np.finfo(dtype).eps)
    image = run_fold(lunar, ops_backend, name, np.dtype(dtype), value)
    expected = sequential_sums(fold_counts(name), value, getattr(torch, dtype))
    np.testing.assert_array_equal(image, expected)
