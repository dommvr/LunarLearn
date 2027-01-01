"""Second derivatives in saturated regions, of window geometry and in backward(create_graph=True)."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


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


@pytest.mark.parametrize("shape", [(1, 3), (3, 1, 1)])
def test_elu_array_alpha_broadcasts_input(lunar, ops_backend, shape):
    # y_ij = elu(a_i; alpha_j), so the gradient of a_i sums the axes that alpha added.
    a = lunar.Tensor([[-0.5], [0.8]], requires_grad=True)
    alpha = np.array([0.5, 1., 2.]).reshape(shape)
    ta = to_torch(a.data, requires_grad=True)
    ty = torch.where(ta > 0, ta, to_torch(alpha) * torch.expm1(ta))
    expected, = torch.autograd.grad((ty ** 2).sum(), ta, create_graph=True)

    y = lunar.ops.elu(a, ops_backend.xp.asarray(alpha))
    (y * y).sum().backward(create_graph=True)
    assert_close_torch(a.grad, expected)
    assert_close_torch(a.grad_tensor, expected)
    second, = lunar.autograd.grad(a.grad_tensor.sum(), a)
    assert_close_torch(second, torch.autograd.grad(expected.sum(), ta)[0])


def _torch_focal(x, target, gamma):
    bce = F.binary_cross_entropy_with_logits(x, target, reduction="none")
    return bce * (-torch.expm1(-bce)) ** gamma


def test_focal_array_gamma_broadcasts_loss(lunar, ops_backend):
    x = lunar.Tensor([[-0.5], [0.8]], requires_grad=True)
    target = lunar.Tensor([[1.], [0.]])
    gamma = np.array([[0.5, 2., 3.]])
    tx = to_torch(x.data, requires_grad=True)
    expected, = torch.autograd.grad(_torch_focal(tx, to_torch(target), to_torch(gamma)).mean(), tx,
                                    create_graph=True)
    loss = lunar.ops.focal(x, target, gamma=ops_backend.xp.asarray(gamma))
    modulation = next(t for t in loss._topological_order() if t.grad_fn == "focal_modulation")
    bce, = modulation._prev
    # The gradient of an intermediate must have its shape too, not only that of the logits.
    first, inner = lunar.autograd.grad(loss, (x, bce), create_graph=True)
    assert inner.shape == bce.shape
    assert_close_torch(first, expected)
    second, = lunar.autograd.grad(first.sum(), x)
    assert_close_torch(second, torch.autograd.grad(expected.sum(), tx)[0])


@pytest.mark.parametrize("gamma", [0.5, 1., 1.5, 2., 3.])
@pytest.mark.parametrize("label", [0., 1.])
@pytest.mark.parametrize("dtype,limit,smallest", [("float32", 130, 1e-34), ("float64", 800, 1e-290)])
def test_focal_derivatives_of_confident_logits(lunar, ops_backend, gamma, label, dtype, limit, smallest):
    logits = np.arange(-limit, limit + 1, dtype=dtype)
    target = lunar.Tensor(np.full(logits.size, label, dtype=dtype), dtype=dtype)
    x = lunar.Tensor(logits, dtype=dtype, requires_grad=True)
    loss = lunar.ops.focal(x, target, gamma=gamma) * logits.size
    first, = lunar.autograd.grad(loss, x, create_graph=True)
    second, = lunar.autograd.grad(first.sum(), x)
    assert first.dtype == second.dtype == dtype
    assert ops_backend.xp.isfinite(first.data).all()
    assert ops_backend.xp.isfinite(second.data).all()

    # With margin m = x for the label 1 and m = -x for the label 0, a confident prediction
    # has bce = q = exp(-m), so f = exp(-k m), k = 1 + gamma. PyTorch returns NaN here.
    k, sign = 1 + gamma, 2 * label - 1
    margin = sign * logits.astype("float64")
    f = np.exp(-k * np.maximum(margin, 0))
    tail = (margin > 16) & (f > smallest)
    assert tail.sum() >= 3
    assert_close_torch(first.data[ops_backend.xp.asarray(tail)], (-sign * k * f)[tail], atol=0)
    assert_close_torch(second.data[ops_backend.xp.asarray(tail)], (k * k * f)[tail], atol=0)


@pytest.mark.parametrize("gamma", [0.5, 2.])
def test_focal_series_meets_the_quotient(lunar, ops_backend, gamma):
    # The rule changes from a series to a division at bce = 0.01, i.e. at x = 4.6.
    x = lunar.Tensor(np.linspace(3, 7, 21), requires_grad=True)
    tx = to_torch(x.data, requires_grad=True)
    ones = np.ones(21)
    value, ref = lunar.ops.focal(x, lunar.Tensor(ones), gamma=gamma), _torch_focal(tx, to_torch(ones), gamma).mean()
    for _ in range(3):
        value, = lunar.autograd.grad(value, x, create_graph=True)
        ref, = torch.autograd.grad(ref, tx, create_graph=True)
        assert_close_torch(value, ref, atol=0)
        value, ref = value.sum(), ref.sum()


@pytest.mark.parametrize("dtype,size", [("float32", 1e30), ("float64", 1e200)])
def test_focal_derivatives_of_huge_logits(lunar, ops_backend, dtype, size):
    # A wrong prediction has f = |x| with the slope sign(x) and no curvature, although x**4 overflows.
    x = lunar.Tensor([-size, size], dtype=dtype, requires_grad=True)
    target = lunar.Tensor([1., 0.], dtype=dtype)
    first, = lunar.autograd.grad(lunar.ops.focal(x, target) * 2, x, create_graph=True)
    second, = lunar.autograd.grad(first.sum(), x)
    assert_close_torch(first, [-1., 1.])
    assert_close_torch(second, [0., 0.])


@pytest.mark.parametrize("dtype,rtol", [("float32", 1e-5), ("float64", 1e-12)])
def test_sigmoid_tail(lunar, ops_backend, dtype, rtol):
    # f' = sigmoid(x) sigmoid(-x) and f'' = f' (1 - 2 sigmoid(x)). For x = 40 they are about
    # exp(-40) and -exp(-40), while y (1 - y) would round to zero.
    lunar.set_dtype(dtype)
    first, second = _two_orders(lunar, lunar.ops.sigmoid, [-40., 40.])
    z = np.exp(-40.)
    slope = z / (1 + z) ** 2
    curve = slope * (1 - z) / (1 + z)
    assert_close_torch(first, np.array([slope, slope], dtype=dtype), rtol=rtol, atol=0)
    assert_close_torch(second, np.array([curve, -curve], dtype=dtype), rtol=rtol, atol=0)
