"""Half precision means outside autocast, including the two paths used by losses."""

import numpy as np
import pytest

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import _as_numpy


@pytest.mark.xfail(strict=True, reason="K-764")
@pytest.mark.parametrize(
    "name, value, loss, derivative",
    [
        ("mean", 0.5, 0.5, 1),
        ("mean_squared_error", 0.5, 0.25, -1),  # 2 * (x - 1)
        ("binary_cross_entropy", 0.5, np.log(2), -2),  # -1 / x
        ("cross_entropy", 0, np.log(2), [0.5, -0.5]),  # softmax - one_hot(1)
        ("nll_loss", -np.log(2), np.log(2), [0, -1]),
    ],
)
def test_large_half_mean(ops_backend, name, value, loss, derivative):
    from lunarlearn.core import Tensor, ops

    n = 66_000
    classes = name in ("cross_entropy", "nll_loss")
    shape = (n, 2) if classes else (n,)
    x = Tensor(np.full(shape, value), dtype=np.float16, requires_grad=True)
    if name == "mean":
        out = ops.mean(x)
    else:
        target = Tensor(np.ones(n), dtype=np.int64 if classes else np.float16)
        out = getattr(ops, name)(x, target)
    out.backward()

    assert out.shape == ()
    assert out.dtype == x.grad.dtype == np.float16
    assert isinstance(x.grad, ops_backend.xp.ndarray)
    np.testing.assert_allclose(out.item(), loss, rtol=np.finfo(np.float16).eps)
    expected = np.broadcast_to(np.asarray(derivative) / n, shape)
    # Subnormal steps are 2^-24. BCE doubles the rounded mean gradient.
    np.testing.assert_allclose(_as_numpy(x.grad), expected, rtol=0, atol=2.0**-24)
