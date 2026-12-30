"""Second derivatives with respect to both operands and incoming gradients."""

import re

import numpy as np
import pytest
import torch

from tests.core import test_ops_a, test_ops_b, test_ops_c
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, check_grad, to_torch

UNSUPPORTED = {"unary_op", "elementwise_op", "renorm", "scatter", "inv", "det", "svd", "solve", "einsum"}
PENDING = {
    "tanh", "im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather", "avg_pool2d",
    "upsample", "dispatch_amp", "relu", "sigmoid", "softmax", "log_softmax", "log_sigmoid", "elu",
    "mean_absolute_error", "mean_squared_error", "nll_loss", "cross_entropy", "binary_cross_entropy",
    "binary_cross_entropy_with_logits", "dice", "binary_cross_entropy_dice", "cosine_similarity",
    "focal", "huber", "kl_divergence", "triplet", "bbox_iou", "iou_loss", "dropout",
}


def _cases():
    for spec in OPS:
        if not spec.differentiable or spec.name in PENDING | UNSUPPORTED:
            continue
        # One smooth case per operation plus changes of rank and broadcasting.
        cases = [case for case in spec.inputs() if case.smooth]
        assert cases, spec.name
        for i, case in enumerate(cases):
            extra = {
                "matmul": {"vectors", "vector-batch", "batch-vector", "cross-broadcast"},
                "dot": {"scalar", "higher-rank"},
                "norm": {"l1", "linf", "min-magnitude", "axes-keepdims"},
                "pad": {"constant", "reflect"},
                "transpose": {"permutation"},
                "split": {"overlapping"},
                "slice": {"repeated-indices"},
            }
            if i == 0 or case.name == "broadcast" or case.name in extra.get(spec.name, ()):
                yield pytest.param(spec, case, id=f"{spec.name}-{case.name}")


def _inputs(args):
    return tuple(t for t in test_ops_b._tensor_operands(args) if t.requires_grad)


def _outputs(value):
    return tuple(t for t in test_ops_b._outputs(value) if t.requires_grad)


def _seeds(lunar, outputs, rng):
    return tuple(lunar.Tensor(rng.standard_normal(t.shape), dtype=t.dtype, requires_grad=True)
                 for t in outputs)


def _project(grads, weights):
    return sum((g * w).sum() for g, w in zip(grads, weights, strict=True))


@pytest.mark.parametrize("spec,case", list(_cases()))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gradient_of_gradient(lunar, ops_backend, spec, case, dtype):
    args = test_ops_b._typed_args(case, dtype)
    inputs = test_ops_b._lunar_args(ops_backend, args, spec.grad_args)
    refs = test_ops_b._torch_args(args, spec.grad_args)
    reference = {"A": test_ops_a, "B": test_ops_b, "C": test_ops_c}[spec.group]._reference
    outputs = _outputs(test_ops_b._lunar_call(spec, case, inputs))
    targets = _outputs(reference(spec, case, refs))
    xs, txs = _inputs(inputs), _inputs(refs)
    rng = np.random.default_rng(42)
    seeds = _seeds(lunar, outputs, rng)
    tseeds = tuple(to_torch(u, requires_grad=True) for u in seeds)
    grad = lunar.autograd.grad
    first = grad(outputs, xs, seeds, create_graph=True)
    ordinary = grad(outputs, xs, seeds, retain_graph=True)
    expected = torch.autograd.grad(targets, txs, tseeds, create_graph=True)
    for actual, plain, ref in zip(first, ordinary, expected, strict=True):
        assert_close_torch(actual, plain)
        assert_close_torch(actual, ref)
    weights = _seeds(lunar, xs, rng)
    second = grad(_project(first, weights), xs + seeds, allow_unused=True)
    expected = torch.autograd.grad(_project(expected, map(to_torch, weights)), txs + tseeds,
                                   allow_unused=True)
    for actual, ref, x in zip(second, expected, txs + tseeds, strict=True):
        # A constant local derivative can be disconnected or an explicit zero.
        assert_close_torch(torch.zeros_like(x) if actual is None else actual,
                           torch.zeros_like(x) if ref is None else ref.clone())


@pytest.mark.parametrize("spec,case", list(_cases()))
def test_gradient_finite_differences(lunar, spec, case):
    from lunarlearn.core.backend import backend

    args = test_ops_b._lunar_args(backend, case.args, spec.grad_args)
    xs = _inputs(args)
    outputs = _outputs(test_ops_b._lunar_call(spec, case, args))
    rng = np.random.default_rng(17)
    seeds = _seeds(lunar, outputs, rng)
    weights = _seeds(lunar, xs, rng)

    def gradient(*values):
        # check_grad uses untracked tensors for the numerical evaluations.
        operands = iter(t.requires_grad_() for t in values[:len(xs)])
        current = list(args)
        for i in spec.grad_args:
            current[i] = test_ops_b._map_arrays(case.args[i], lambda _: next(operands))
        result = _outputs(test_ops_b._lunar_call(spec, case, current))
        grads = lunar.autograd.grad(result, _inputs(current), values[len(xs):], create_graph=True)
        # Linear functions have no path back to x. Give check_grad explicit zeros.
        return _project(grads, weights) + sum(t.sum() * 0 for t in values)

    check_grad(gradient, xs + seeds)


@pytest.mark.parametrize("spec", [s for s in OPS if s.name in UNSUPPORTED], ids=lambda s: s.name)
def test_unsupported(lunar, ops_backend, spec):
    case = spec.inputs()[0]
    args = test_ops_b._lunar_args(ops_backend, case.args, spec.grad_args)
    y = _outputs(test_ops_b._lunar_call(spec, case, args))[0]
    name = case.args[-1] if spec.name in ("unary_op", "elementwise_op") else spec.name
    with pytest.raises(NotImplementedError, match=re.escape(name)):
        lunar.autograd.grad(y, _inputs(args), lunar.ops.ones_like(y), create_graph=True)


def test_repeated_parent_third_order_and_hooks(lunar, ops_backend):
    x = lunar.Tensor(2., requires_grad=True)
    activations = []
    x.register_activation_hook(activations.append)
    squared = x * x
    y = squared * squared
    grad = lunar.autograd.grad
    with ops_backend.no_grad():
        first, = grad(y, x, create_graph=True)
        second, = grad(first, x, create_graph=True)
        third, = grad(second, x)
    assert len(activations) == 1
    assert [g.item() for g in (first, second, third)] == [32., 48., 48.]


@pytest.mark.parametrize("power", [1, 2])
def test_power_at_zero_and_copy(lunar, ops_backend, power):
    x = lunar.Tensor(0., requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    first, = lunar.autograd.grad(x.clone().astype("float32") ** power, x, create_graph=True)
    expected, = torch.autograd.grad(tx.clone().float() ** power, tx, create_graph=True)
    assert first.dtype == x.dtype
    assert_close_torch(first, expected)
    second, = lunar.autograd.grad(first, x)
    ref, = torch.autograd.grad(expected, tx)
    assert_close_torch(second, ref)


def test_unsupported_rule_outside_path(lunar):
    x = lunar.Tensor(2., requires_grad=True)
    z = lunar.Tensor(3., requires_grad=True)
    other = lunar.ops.unary_op(z, lambda t: t * t, lambda g, t: 2 * t * g, "square")
    y = x * other
    grad = lunar.autograd.grad
    with pytest.raises(ValueError, match="retain_graph"):
        grad(y, x, create_graph=True, retain_graph=False)
    dx, = grad(y, x, create_graph=True)
    assert dx.item() == 9.
    assert grad(dx, z)[0].item() == 6.


@pytest.mark.parametrize("order", [3, -1])
def test_unsupported_norm(lunar, ops_backend, order):
    x = lunar.Tensor([1., 2.], requires_grad=True)
    with pytest.raises(NotImplementedError, match="norm"):
        lunar.autograd.grad(lunar.ops.norm(x, ord=order), x, create_graph=True)


def test_zero_norm_rule(lunar, ops_backend):
    x = lunar.Tensor([0., 1., 2.], requires_grad=True)
    seed = lunar.Tensor(0.5, requires_grad=True)
    dx, = lunar.autograd.grad(lunar.ops.norm(x, ord=0), x, seed, create_graph=True)
    assert_close_torch(dx, np.zeros(3))
    assert lunar.autograd.grad(dx.sum(), seed)[0].item() == 0


def test_cumsum_after_freezing_parent(lunar, ops_backend):
    x, u, v = (lunar.Tensor(row, requires_grad=True) for row in
               ([1., 3., 2.], [-1., 2., 4.], [3., 0., -1.]))
    tx, tu, tv = (to_torch(t, requires_grad=True) for t in (x, u, v))
    dx, = lunar.autograd.grad(lunar.ops.cumsum(x, axis=0), x, u, create_graph=True)
    tdx, = torch.autograd.grad(tx.cumsum(0), tx, tu, create_graph=True)
    x.requires_grad = False
    tx.requires_grad_(False)
    x.grad = saved = ops_backend.xp.ones_like(x.data)
    du, = lunar.autograd.grad(dx, u, v, create_graph=True)
    tdu, = torch.autograd.grad(tdx, tu, tv, create_graph=True)
    dv, = lunar.autograd.grad(du, v, u, create_graph=True)
    tdv, = torch.autograd.grad(tdu, tv, tu)
    assert_close_torch(dv, tdv)
    assert x.grad is saved and not x.requires_grad


def test_linear_adjoint_alternates_and_owns_storage(lunar, ops_backend):
    x = lunar.Tensor([[1., 2.], [3., 4.]], requires_grad=True)
    u = lunar.Tensor([2., 3.], requires_grad=True)
    v = lunar.Tensor([[1., 0.], [2., 4.]], requires_grad=True)
    grad = lunar.autograd.grad
    dx, = grad(x.sum(axis=1), x, u, create_graph=True)
    du, = grad(dx, u, v, create_graph=True)
    dv, = grad(du, v, u)
    assert_close_torch(dx, [[2., 2.], [3., 3.]])
    assert_close_torch(du, [1., 6.])
    assert_close_torch(dv, dx)
    dx.data[...] = -1
    assert_close_torch(u, [2., 3.])
    assert_close_torch(dv, [[2., 2.], [3., 3.]])


def test_repeated_concatenation_and_stack(lunar, ops_backend):
    x = lunar.Tensor([1., -2.], requires_grad=True)
    y = lunar.ops.stack([x, x], axis=-1)
    z = lunar.ops.concatenate([y, y], axis=None)
    dx, = lunar.autograd.grad((z * z).sum(), x, create_graph=True)
    assert_close_torch(dx, [8., -16.])
    assert_close_torch(lunar.autograd.grad(dx.sum(), x)[0], [8., 8.])
