"""Second derivatives in saturated regions, of window geometry and in backward(create_graph=True)."""

import numpy as np
import pytest

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch


def _two_orders(lunar, fn, values):
    x = lunar.Tensor(values, requires_grad=True)
    first, = lunar.autograd.grad(fn(x).sum(), x, create_graph=True)
    second, = lunar.autograd.grad(first.sum(), x)
    return first, second


def test_log_sigmoid_tail(lunar, ops_backend):
    # f' = sigmoid(-x) and f'' = -sigmoid(x) sigmoid(-x). For x = 40 both are about exp(-40),
    # and 1 - sigmoid(x) would round to zero.
    first, second = _two_orders(lunar, lunar.ops.log_sigmoid, [40.])
    z = np.exp(-40.)
    assert_close_torch(first, [z / (1 + z)], atol=0)
    assert_close_torch(second, [-z / (1 + z) ** 2], atol=0)


def test_elu_slope_at_zero(lunar, ops_backend):
    # Zero belongs to the branch alpha (exp(x) - 1), as in PyTorch.
    x = lunar.Tensor([0., 1.], requires_grad=True)
    first, = lunar.autograd.grad(lunar.ops.elu(x, 0.7).sum(), x, create_graph=True)
    assert_close_torch(first, [0.7, 1.])


def test_focal_tail_and_saturation(lunar, ops_backend):
    # For the label 1 the BCE is b = log(1 + exp(-x)). A small b gives 1 - exp(-b) = b, so
    # f = b^3 = exp(-3x) with f' = -3 exp(-3x) and f'' = 9 exp(-3x). At x = 1000 all are zero.
    first, second = _two_orders(lunar, lambda x: lunar.ops.focal(x, lunar.Tensor([1.]), gamma=2.), [40.])
    assert_close_torch(first, [-3 * np.exp(-120.)], atol=0)
    assert_close_torch(second, [9 * np.exp(-120.)], atol=0)
    for value in _two_orders(lunar, lambda x: lunar.ops.focal(x, lunar.Tensor([1.]), gamma=2.), [1000.]):
        assert_close_torch(value, [0.], atol=0)


@pytest.mark.parametrize("shape,apply", [
    pytest.param((16, 12), lambda ops, c: ops.col2im(c, (2, 4, 4, 5), (2, 2), 1, dilation=2), id="col2im"),
    pytest.param((16, 12), lambda ops, c: ops.col2im_transpose_gather(
        c, (2, 4, 2, 3), (2, 2), 2, (2, 4, 3, 5), padding=1, dilation=2, groups=2), id="transposed"),
    pytest.param((2, 1, 3, 4), lambda ops, a: ops.upsample(a, size=(5, 7), mode="nearest"), id="nearest-size"),
    pytest.param((2, 1, 3, 4), lambda ops, a: ops.upsample(a, size=(5, 7)), id="bilinear-size"),
])
def test_seed_derivative_repeats_the_forward_map(lunar, ops_backend, shape, apply):
    # The gradient of y = L x is L.T u. Its product with v differentiates to L v, that is, to
    # the operation applied to v. PyTorch checks the operation itself in test_ops_c.
    rng = np.random.default_rng(42)
    x = lunar.Tensor(rng.normal(size=shape), requires_grad=True)
    y = apply(lunar.ops, x)
    u = lunar.Tensor(rng.normal(size=y.shape), requires_grad=True)
    v = lunar.Tensor(rng.normal(size=shape))
    dx, = lunar.autograd.grad(y, x, u, create_graph=True)
    du, = lunar.autograd.grad(dx, u, v)
    assert_close_torch(du, apply(lunar.ops, v))


def test_loaded_gradient_drops_the_old_graph(lunar, ops_backend):
    # A loaded gradient is a constant, so grad_tensor would no longer describe it.
    source, target = lunar.Parameter([2.]), lunar.Parameter([3.])
    for weight in (source, target):
        (weight.master ** 3).sum().backward(create_graph=True)
    target.load_state_dict(source.state_dict())
    assert_close_torch(target.grad, [12.])
    assert target.grad_tensor is None

    x, y = source.master, lunar.Tensor([3.], requires_grad=True)
    (y ** 3).sum().backward(create_graph=True)
    y.load_state_dict(x.state_dict())
    assert_close_torch(y.grad, [12.])
    assert y.grad_tensor is None


@pytest.mark.parametrize("wrap", [False, True])
def test_backward_seed_types(lunar, ops_backend, wrap):
    xp = ops_backend.xp
    x = lunar.Tensor([2.], requires_grad=True)
    y = x * x
    y.retain_grad()

    def seed(value, dtype):
        array = xp.asarray([value], dtype=dtype)
        return lunar.Tensor(array, dtype=dtype) if wrap else array

    with pytest.raises(RuntimeError, match="[Cc]omplex"):
        y.backward(seed(1 + 2j, "complex128"), create_graph=True)
    assert x.grad is None and y.grad is None
    y.backward(seed(0.5, "float32"), create_graph=True)
    assert y.grad_tensor.dtype == y.grad.dtype == y.dtype
    assert_close_torch(x.grad_tensor, [2.])
