"""Second derivatives with respect to both operands and incoming gradients."""

import re
import types
import weakref

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.nn.activations import ACTIVATIONS, get_activation
from lunarlearn.nn.layers.averagepool2d import AveragePool2D
from lunarlearn.nn.layers.conv_nd import Conv1D, Conv2D, Conv3D
from lunarlearn.nn.layers.conv_transpose_nd import Conv2DTranspose
from lunarlearn.nn.layers.maxpool2d import MaxPool2D
from tests.core import test_ops_a, test_ops_b, test_ops_c, test_ops_d
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
from tests.core.tensor.test_graph_release import without_gc as without_gc
from tests.helpers import assert_close_torch, check_grad, to_torch
from tests.nn.activations.test_activations import _REFERENCES, _VALUES

UNSUPPORTED = {"unary_op", "elementwise_op", "renorm", "scatter", "inv", "det", "svd", "solve", "einsum"}
PENDING = set()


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
                "softmax": {"first-axis"},
                "log_softmax": {"epsilon", "negative-axis"},
                "focal": {"broadcast-alpha-gamma", "gamma-zero"},
                "upsample": {"nearest", "half-pixel"},
            }
            if i == 0 or case.name == "broadcast" or case.name in extra.get(spec.name, ()):
                yield pytest.param(spec, case, id=f"{spec.name}-{case.name}")


def _inputs(args):
    return tuple(t for t in test_ops_b._tensor_operands(args) if t.requires_grad)


def _outputs(value):
    return tuple(t for t in test_ops_b._outputs(value) if t.requires_grad)


def _seeds(lunar, outputs, rng):
    return tuple(lunar.Tensor(rng.standard_normal(t.shape), dtype=t.data.dtype, requires_grad=True)
                 for t in outputs)


def _project(grads, weights):
    return sum((g * w).sum() for g, w in zip(grads, weights, strict=True))


@pytest.mark.parametrize("spec,case", list(_cases()))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gradient_of_gradient(lunar, ops_backend, spec, case, dtype):
    args = test_ops_b._typed_args(case, dtype)
    inputs = test_ops_b._lunar_args(ops_backend, args, spec.grad_args)
    refs = test_ops_b._torch_args(args, spec.grad_args)
    if spec.name == "dropout":
        factors = test_ops_d._dropout_factors(ops_backend, refs[0].shape, refs[1], **case.kwargs)
        target = refs[0] * to_torch(factors.astype(dtype))
        ops_backend.set_seed(test_ops_d._SEED)
    elif spec.group == "D":
        target = test_ops_d._reference(spec, case, refs, dtype)
    else:
        reference = {"A": test_ops_a, "B": test_ops_b, "C": test_ops_c}[spec.group]._reference
        target = reference(spec, case, refs)
    outputs = _outputs(test_ops_b._lunar_call(spec, case, inputs))
    _compare_derivatives(lunar, outputs, _outputs(target), _inputs(inputs), _inputs(refs))


def _compare_derivatives(lunar, outputs, targets, xs, txs):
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
    _check_gradient(lunar, spec, case)


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_gradient_finite_differences(lunar, gpu):
    lunar.use_gpu(warmup=False)
    for param in _cases():
        _check_gradient(lunar, *param.values)


def _check_gradient(lunar, spec, case):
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
        if spec.name == "dropout":
            backend.set_seed(test_ops_d._SEED)
        result = _outputs(test_ops_b._lunar_call(spec, case, current))
        grads = lunar.autograd.grad(result, _inputs(current), values[len(xs):], create_graph=True)
        # Linear functions have no path back to x. Give check_grad explicit zeros.
        return _project(grads, weights) + sum(t.sum() * 0 for t in values)

    check_grad(gradient, xs + seeds)


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_activation_derivatives(lunar, ops_backend, name):
    x = lunar.Tensor(_VALUES, requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    _compare_derivatives(lunar, (get_activation(name)(x),), (_REFERENCES[name](tx),), (x,), (tx,))


def test_relu_zero_and_log_softmax_ties(lunar, ops_backend):
    for spec in OPS:
        if spec.name in ("relu", "log_softmax"):
            for case in spec.inputs():
                if case.name in ("zero", "epsilon-ties"):
                    test_gradient_of_gradient(lunar, ops_backend, spec, case, np.float64)


@pytest.mark.parametrize("name", ["sigmoid", "softplus"])
def test_activation_tail_curvature(lunar, ops_backend, name):
    x = lunar.Tensor([-40., 40.], requires_grad=True)
    first, = lunar.autograd.grad(get_activation(name)(x).sum(), x, create_graph=True)
    second, = lunar.autograd.grad(first.sum(), x)
    z = np.exp(-40.)
    slope = z / (1 + z)**2
    expected = [slope, slope] if name == "softplus" else np.array([1., -1.]) * slope * (1 - z) / (1 + z)
    assert_close_torch(second, expected, atol=0)


@pytest.mark.parametrize("soft", [True, False])
def test_smoothed_cross_entropy(lunar, ops_backend, soft):
    x = lunar.Tensor(_VALUES, requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    target = np.array([[.2, .5, .3], [.6, .3, .1]]) if soft else np.array([1, -100])
    labels = lunar.Tensor(target, dtype=target.dtype, requires_grad=soft)
    tlabels = to_torch(labels, requires_grad=soft)
    loss = lunar.ops.cross_entropy(x, labels, label_smoothing=.2, ignore_index=None if soft else -100)
    ref = torch.nn.functional.cross_entropy(tx, tlabels, label_smoothing=.2)
    _compare_derivatives(lunar, (loss,), (ref,), _inputs((x, labels)), _inputs((tx, tlabels)))


@pytest.mark.parametrize("layer_cls,conv,dim", [
    (Conv1D, F.conv1d, 1), (Conv2D, F.conv2d, 2), (Conv3D, F.conv3d, 3),
    (Conv2DTranspose, F.conv_transpose2d, 2),
])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_convolution_derivatives(lunar, ops_backend, layer_cls, conv, dim, groups):
    rng = np.random.default_rng(42)
    x = lunar.Tensor(rng.normal(size=(2, 4, *((4,) * dim))), requires_grad=True)
    layer = layer_cls(4, 2, strides=2, dilation=2, padding=1, groups=groups)
    layer.initialize(x.shape[1:])
    xs = (x, layer.W, layer.b)
    tx, w, b = txs = tuple(to_torch(t.data, requires_grad=True) for t in xs)
    for custom in ([False, True] if x.device == "gpu" else [False]):
        ref = conv(tx, w.flatten(0, 1), b.flatten(), stride=2, padding=1, dilation=2, groups=groups)
        with ops_backend.custom_kernels(custom):
            output = layer(x)
        # A change in the ambient setting must not change the forward geometry.
        with ops_backend.custom_kernels(not custom):
            _compare_derivatives(lunar, (output,), (ref,), xs, txs)


def test_grouped_window_seed_gradient(lunar, ops_backend):
    # ConvND can flatten away a missing group axis. Inspect L v directly at
    # the seed of L.T u, before the next matrix product reshapes it.
    rng = np.random.default_rng(42)
    x = lunar.Tensor(rng.normal(size=(2, 4, 4, 5)), requires_grad=True)
    columns = lunar.ops._im2col_impl(x, (2, 2), 1, split_groups=2)
    seed = lunar.Tensor(rng.normal(size=(2, 8, 24)), requires_grad=True)
    dx, = lunar.autograd.grad(columns, x, seed, create_graph=True)
    v = lunar.Tensor(rng.normal(size=x.shape))
    du, = lunar.autograd.grad(dx, seed, v)
    expected = F.unfold(to_torch(v), 2).permute(1, 2, 0).reshape(2, 8, 24)
    assert_close_torch(du, expected)


@pytest.mark.parametrize("pool,reference", [(MaxPool2D, F.max_pool2d), (AveragePool2D, F.avg_pool2d)])
def test_pooling_derivatives(lunar, ops_backend, pool, reference):
    x = lunar.Tensor(np.random.default_rng(42).normal(size=(2, 2, 4, 5)), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    for custom in ([False, True] if x.device == "gpu" else [False]):
        with ops_backend.custom_kernels(custom):
            output = pool(2, 1, padding=1)(x)
            _compare_derivatives(lunar, (output,), (reference(tx, 2, 1, 1),), (x,), (tx,))


@pytest.mark.gpu
def test_window_fallback_derivatives(lunar, gpu):
    from lunarlearn.core.backend import backend

    lunar.use_gpu(warmup=False)
    with backend.custom_kernels(False):
        for param in _cases():
            spec, case = param.values
            if spec.name in {"im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather",
                             "upsample", "avg_pool2d"}:
                test_gradient_of_gradient(lunar, backend, spec, case, np.float32)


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


def test_backward_accumulates_and_clears_graph(lunar, ops_backend):
    x = lunar.Parameter([2., -3.])
    y = x.to_compute() ** 3
    y.retain_grad()
    seed = lunar.Tensor([0.5, 1.], requires_grad=True)
    tx, tu = (to_torch(t.data, requires_grad=True) for t in (x, seed))
    expected, = torch.autograd.grad(tx ** 3, tx, tu, create_graph=True)
    assert x.grad_tensor is y.grad_tensor is None
    with pytest.raises(ValueError, match="retain_graph"):
        y.backward(seed, retain_graph=False, create_graph=True)
    for count in (1, 2):
        with ops_backend.no_grad():
            y.backward(seed, create_graph=True)
        assert isinstance(x.grad, ops_backend.xp.ndarray)
        assert_close_torch(x.grad, expected * count)
        assert_close_torch(x.grad_tensor, expected * count)
        assert_close_torch(y.grad_tensor, tu * count)
        assert "grad_tensor" not in x.state_dict()
        assert "grad_tensor" not in x.master.state_dict()
    second = lunar.autograd.grad(x.grad_tensor.sum(), (x, seed), retain_graph=True)
    refs = torch.autograd.grad(2 * expected.sum(), (tx, tu))
    for value, ref in zip(second, refs, strict=True):
        assert_close_torch(value, ref)
    y.backward(seed)
    assert_close_torch(x.grad, 3 * expected)
    assert x.grad_tensor is y.grad_tensor is None
    (x.master * x.master).sum().backward(create_graph=True)
    assert x.grad_tensor is not None
    x.zero_grad()
    assert x.grad is x.grad_tensor is None


def test_processor_and_optimizer_use_arrays(lunar, ops_backend):
    from lunarlearn.nn.layers.dense import Dense
    from lunarlearn.nn.optim.optimizers.sgd import SGD
    from lunarlearn.train.gradient_processor.gradient_processor import GradientProcessor

    layer = Dense(1)
    x = lunar.Tensor([[2., -3.]])
    out = layer(x)
    before = to_torch(layer.W.data)
    out.backward(create_graph=True)
    processor = GradientProcessor({"clip_value": 1.})
    processor.accumulate()
    assert processor.process(layer)
    assert_close_torch(layer.W.grad, [[1., -1.]])
    assert_close_torch(layer.W.grad_tensor, [[2., -3.]])
    opt = SGD(0.25)
    opt.step(layer.parameters())
    assert_close_torch(layer.W.data, before - torch.tensor([[.25, -.25]]))
    opt.zero_grad(layer.parameters())
    assert layer.W.grad is layer.W.grad_tensor is None


def test_mlp_hessian_vector_product(lunar, ops_backend):
    from lunarlearn.nn.layers.dense import Dense
    from lunarlearn.nn.loss.loss import MeanSquaredError

    x = lunar.Tensor([[.5, -.2], [-.3, .7]], requires_grad=True)
    target = lunar.Tensor([[.2], [-.4]])
    hidden, head = Dense(3, activation="tanh"), Dense(1)
    loss = MeanSquaredError()(head(hidden(x)), target)
    xs = (x, hidden.W, hidden.b, head.W, head.b)
    txs = tuple(to_torch(t.data, requires_grad=True) for t in xs)
    tx, w1, b1, w2, b2 = txs
    output = (tx @ w1.T + b1).tanh() @ w2.T + b2
    expected = (output - to_torch(target)).square().mean()
    vectors = _seeds(lunar, xs, np.random.default_rng(42))
    grads = lunar.autograd.grad(loss, xs, create_graph=True)
    refs = torch.autograd.grad(expected, txs, create_graph=True)
    _project(grads, vectors).backward()
    hvp = torch.autograd.grad(_project(refs, map(to_torch, vectors)), txs)
    for t, ref in zip(xs, hvp, strict=True):
        assert_close_torch(t.grad, ref)


def test_release_both_graphs(lunar, ops_backend, without_gc):
    x = lunar.Tensor([.2, -.8], requires_grad=True)
    hidden = lunar.ops.tanh(x * x)
    loss = (hidden * hidden).sum()
    loss.backward(create_graph=True)
    first = x.grad_tensor
    final = first.sum()
    refs = [weakref.ref(t) for t in final._topological_order() if t._prev and t is not final]
    assert refs
    del hidden, loss, first
    final.backward()
    assert x.grad_tensor is None
    assert all(ref() is None for ref in refs)


def _captured_arrays(obj, visited):
    """Follow closure cells, defaults and containers, stopping at arrays and tensors."""
    if id(obj) in visited:
        return set()
    visited.add(id(obj))
    if isinstance(obj, np.ndarray):
        return {id(obj)}
    if hasattr(obj, "_prev"):
        return {id(obj.data)}
    if isinstance(obj, types.FunctionType):
        obj = (*(obj.__defaults__ or ()), *(cell.cell_contents for cell in obj.__closure__ or ()))
    if isinstance(obj, (tuple, list)):
        return set().union(*(_captured_arrays(item, visited) for item in obj))
    return set()


def test_rules_retain_no_extra_arrays(lunar, without_gc):
    from lunarlearn.core.backend import backend

    for param in _cases():
        spec, case = param.values
        args = test_ops_b._lunar_args(backend, case.args, spec.grad_args)
        for out in _outputs(test_ops_b._lunar_call(spec, case, args)):
            for t in out._topological_order():
                existing = _captured_arrays((t._prev, t._backward), set())
                assert _captured_arrays(t._tensor_rules, set()) <= existing, spec.name
