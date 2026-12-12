"""Creation, activations, losses, and random operations on CPU and GPU."""

import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import OPS_DEVICE, run_gpu_suite
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS, InputCase
from tests.helpers import assert_close_torch, check_grad, to_torch

_SPECS = {spec.name: spec for spec in OPS if spec.group == "D"}
_CREATION = {
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "arange",
    "eye",
    "random_normal",
    "random_uniform",
}
_RANDOM = {"random_normal", "random_uniform", "dropout", "multinomial"}
_DTYPES = (np.float32, np.float64)
_SEED = 997


def _params(kind, *, typed=False):
    for spec in _SPECS.values():
        if kind == "forward" and spec.name in _RANDOM:
            continue
        if kind == "random" and spec.name not in _RANDOM:
            continue
        if (
            kind in {"backward", "fortran", "numeric", "hook"}
            and not spec.differentiable
        ):
            continue
        cases = spec.inputs()[:1] if kind == "hook" else spec.inputs()
        for case in cases:
            if kind == "numeric" and not case.smooth:
                continue
            if (
                spec.name == "dropout"
                and case.name == "statistics"
                and kind != "random"
            ):
                continue
            for dtype in _DTYPES if typed else (None,):
                args = (spec, case)
                test_id = f"{spec.name}-{case.name}"
                if dtype is not None:
                    args += (dtype,)
                    test_id += f"-{dtype.__name__}"
                yield pytest.param(*args, id=test_id)


def _lunar_inputs(backend, spec, case, dtype, *, grad=False, order="C"):
    from lunarlearn.core.tensor.tensor import Tensor

    args = []
    for i, value in enumerate(case.args):
        if isinstance(value, np.ndarray):
            input_dtype = dtype if value.dtype.kind == "f" else value.dtype
            value = Tensor(
                backend.xp.array(value, dtype=input_dtype, order=order),
                dtype=input_dtype,
                requires_grad=grad and (i in spec.grad_args or not spec.differentiable),
            )
            if (
                order == "F"
                and value.ndim >= 2
                and all(size > 1 for size in value.shape)
            ):
                assert value.data.flags.f_contiguous
                assert not value.data.flags.c_contiguous
        args.append(value)
    return tuple(args)


def _torch_inputs(spec, case, dtype, *, grad=False):
    return tuple(
        to_torch(
            value.astype(dtype) if value.dtype.kind == "f" else value,
            requires_grad=grad and (i in spec.grad_args or not spec.differentiable),
        )
        if isinstance(value, np.ndarray)
        else value
        for i, value in enumerate(case.args)
    )


def _call(spec, case, args, dtype=np.float64):
    from lunarlearn.core.tensor import ops

    kwargs = case.kwargs
    if spec.name in _CREATION and (case.name != "default" or dtype is np.float32):
        kwargs = {**kwargs, "dtype": dtype}
    return getattr(ops, spec.name)(*args, **kwargs)


def _dice_loss(probs, target, smooth=1.0):
    intersection = torch.dot(probs.flatten(), target.flatten())
    return 1 - (2 * intersection + smooth) / (probs.sum() + target.sum() + smooth)


def _intersection_over_union(a, b, eps):
    low1, high1 = a[..., :2], a[..., 2:]
    low2, high2 = b[..., :2], b[..., 2:]
    common = (torch.minimum(high1, high2) - torch.maximum(low1, low2)).clamp_min(0)
    intersection = common.prod(dim=-1)
    areas = (high1 - low1).prod(dim=-1) + (high2 - low2).prod(dim=-1)
    return intersection / (areas - intersection + eps)


def _log_probabilities(a, axis, epsilon):
    if epsilon is None:
        return F.log_softmax(a, dim=axis)
    # Adding epsilon to each shifted exponential adds C * epsilon to its sum.
    peak = a.amax(dim=axis, keepdim=True)
    correction = peak + np.log(a.shape[axis] * epsilon)
    log_z = torch.logaddexp(torch.logsumexp(a, dim=axis, keepdim=True), correction)
    return a - log_z


def _reference(spec, case, args, dtype):
    name, op, kwargs = spec.name, spec.torch_op, case.kwargs
    if name in _CREATION:
        torch_dtype = torch.float32 if dtype is np.float32 else torch.float64
        return op(*args, dtype=torch_dtype)
    if name == "dispatch_amp":
        return args[2] * kwargs.get("scale", 2.0)
    if name == "softmax":
        return op(args[0], dim=kwargs.get("axis", -1))
    if name == "log_softmax":
        return _log_probabilities(
            args[0], kwargs.get("axis", -1), kwargs.get("epsilon")
        )
    if name == "cross_entropy":
        a, target = args
        a = a.movedim(kwargs.get("axis", -1), 1)
        if "epsilon" in kwargs:
            return F.nll_loss(_log_probabilities(a, 1, kwargs["epsilon"]), target)
        return op(a, target)
    if name in {
        "mean_absolute_error",
        "mean_squared_error",
        "huber",
        "binary_cross_entropy_with_logits",
        "focal",
    }:
        a, target = torch.broadcast_tensors(*args)
        if name == "focal":
            # The focusing factor is computed per element before the mean.
            bce = F.binary_cross_entropy_with_logits(a, target, reduction="none")
            return (
                kwargs.get("alpha", 1.0)
                * (-torch.expm1(-bce)).pow(kwargs.get("gamma", 2.0))
                * bce
            ).mean()
        return op(a, target, **kwargs)
    if name == "binary_cross_entropy":
        a, target = args
        if a.ndim > 1 and target.ndim == 1:
            target = target[:, None]
        a, target = torch.broadcast_tensors(a, target)
        epsilon = kwargs.get("epsilon", 1e-15)
        return op(a.clamp(epsilon, 1 - epsilon), target)
    if name == "dice":
        return _dice_loss(*args, **kwargs)
    if name == "binary_cross_entropy_dice":
        logits, target = args
        return F.binary_cross_entropy_with_logits(logits, target) + _dice_loss(
            logits.sigmoid(), target
        )
    if name == "cosine_similarity":
        if "epsilon" not in kwargs:
            return (1 - op(*args, dim=1, eps=1e-15)).mean()
        # Differentiate the norm floor directly for vectors shorter than epsilon.
        a, b = args
        eps = kwargs["epsilon"]
        norms = a.norm(dim=1).clamp_min(eps) * b.norm(dim=1).clamp_min(eps)
        return (1 - (a * b).sum(dim=1) / norms).mean()
    if name == "kl_divergence":
        a, target = torch.broadcast_tensors(*args)
        if "epsilon" in kwargs:
            epsilon = kwargs["epsilon"]
            return (
                (
                    target
                    * ((target + epsilon).log() - a.clamp(epsilon, 1 - epsilon).log())
                )
                .sum(dim=1)
                .mean()
            )
        return op(a.log(), target, reduction="batchmean")
    if name == "triplet":
        # Unit embeddings with squared distances use the cosine margin hinge.
        a, p, n = [value + kwargs.get("epsilon", 1e-6) for value in args]
        sim_pos = F.cosine_similarity(a, p, dim=1)
        sim_neg = F.cosine_similarity(a, n, dim=1)
        return (2 * (sim_neg - sim_pos) + kwargs.get("margin", 0.2)).relu().mean()
    if name in {"bbox_iou", "iou_loss"}:
        overlap = _intersection_over_union(*args, kwargs.get("eps", 1e-7))
        return 1 - overlap if name == "iou_loss" else overlap
    return op(*args, **kwargs)


def _assert_output(backend, out, ref):
    assert isinstance(out.data, backend.xp.ndarray)
    assert out.dtype == ref.detach().numpy().dtype
    assert_close_torch(out, ref)


@pytest.mark.parametrize(
    ("spec", "case", "dtype"), list(_params("forward", typed=True))
)
def test_forward(ops_backend, spec, case, dtype):
    track_source = not spec.differentiable
    args = _lunar_inputs(ops_backend, spec, case, dtype, grad=track_source)
    refs = _torch_inputs(spec, case, dtype, grad=track_source)
    expected = _reference(spec, case, refs, dtype)
    actual = _call(spec, case, args, dtype)
    _assert_output(ops_backend, actual, expected)
    assert actual.requires_grad == expected.requires_grad
    if spec.name == "stop_gradient":
        assert not ops_backend.xp.shares_memory(actual.data, args[0].data)
        # Backpropagate through a downstream product with the original input.
        # Only the undetached factor contributes to its gradient.
        (actual * args[0]).sum().backward()
        assert_close_torch(args[0].grad, refs[0].detach())


def _dropout_factors(backend, shape, keep_prob, training=True):
    if not training or keep_prob == 1.0:
        return np.ones(shape)
    backend.set_seed(_SEED)
    factors = (backend.xp.random.random(shape) < keep_prob) / keep_prob
    return factors.get() if backend.get_device() == "gpu" else factors


def _assert_backward(
    backend, spec, case, dtype, *, order="C", hook=False, parameter_index=None
):
    args = _lunar_inputs(backend, spec, case, dtype, grad=True, order=order)
    if parameter_index is not None:
        from lunarlearn.core.tensor.parameter import Parameter

        args = list(args)
        args[parameter_index] = Parameter(args[parameter_index].data)

    refs = _torch_inputs(spec, case, dtype, grad=True)
    if spec.name == "dropout":
        factors = _dropout_factors(backend, refs[0].shape, refs[1], **case.kwargs)
        expected = refs[0] * to_torch(factors.astype(dtype))
        backend.set_seed(_SEED)
    else:
        expected = _reference(spec, case, refs, dtype)

    originals = []
    if hook:

        def replace(out):
            out.retain_grad()
            originals.append(out)
            return out * 0.7

        hook_index = spec.grad_args[0] if parameter_index is None else parameter_index
        args[hook_index].register_activation_hook(replace)

    actual = _call(spec, case, args, dtype)
    if hook:
        assert len(originals) == 1
        _assert_output(backend, originals[0], expected)
        expected = expected * 0.7
    if hook or parameter_index is not None:
        _assert_output(backend, actual, expected)

    upstream = np.random.default_rng(0).standard_normal(expected.shape).astype(dtype)
    expected.backward(to_torch(upstream))
    assert actual.requires_grad
    actual.backward(backend.xp.asarray(upstream))
    for i in spec.grad_args:
        assert args[i].grad is not None
        assert args[i].grad.dtype == refs[i].grad.numpy().dtype
        assert_close_torch(args[i].grad, refs[i].grad)
    for original in originals:
        assert_close_torch(original.grad, 0.7 * upstream)


@pytest.mark.parametrize(
    ("spec", "case", "dtype"), list(_params("backward", typed=True))
)
def test_backward(ops_backend, spec, case, dtype):
    _assert_backward(ops_backend, spec, case, dtype)


@pytest.mark.parametrize(("spec", "case"), list(_params("fortran")))
def test_backward_fortran_layout(ops_backend, spec, case):
    _assert_backward(ops_backend, spec, case, np.float64, order="F")


@pytest.mark.parametrize(("spec", "case"), list(_params("hook")))
def test_activation_hook_replaces_output(ops_backend, spec, case):
    _assert_backward(ops_backend, spec, case, np.float64, hook=True)


@pytest.mark.xfail(strict=True, reason="K-196", raises=TypeError)
@pytest.mark.parametrize("hook", [False, True], ids=["plain", "hook"])
@pytest.mark.parametrize(
    ("spec", "position"),
    [
        pytest.param(_SPECS[name], position, id=f"{name}-{operand}")
        for name, operands in [
            ("triplet", ("anchor", "positive", "negative")),
            ("bbox_iou", ("boxes1", "boxes2")),
            ("iou_loss", ("boxes1", "boxes2")),
        ]
        for position, operand in enumerate(operands)
    ],
)
def test_composite_accepts_parameter(ops_backend, spec, position, hook):
    _assert_backward(
        ops_backend,
        spec,
        spec.inputs()[0],
        np.float64,
        hook=hook,
        parameter_index=position,
    )


@pytest.mark.parametrize(("spec", "case"), list(_params("numeric")))
def test_backward_finite_differences(ops_backend, spec, case):
    fixed = _lunar_inputs(ops_backend, spec, case, np.float64)

    def fn(*variables):
        args = list(fixed)
        for i, var in zip(spec.grad_args, variables, strict=True):
            args[i] = var
        if spec.name == "dropout":
            # Keep the Bernoulli mask fixed for both sides of each difference.
            ops_backend.set_seed(_SEED)
        return _call(spec, case, args)

    check_grad(fn, [case.args[i] for i in spec.grad_args])


@pytest.mark.parametrize(("spec", "case", "dtype"), list(_params("random", typed=True)))
def test_random_properties(ops_backend, spec, case, dtype):
    xp = ops_backend.xp
    args = _lunar_inputs(ops_backend, spec, case, dtype, grad=True)
    ops_backend.set_seed(_SEED)
    out = _call(spec, case, args, dtype)
    ops_backend.set_seed(_SEED)
    repeated = _call(spec, case, args, dtype)
    assert isinstance(out.data, xp.ndarray)
    assert bool(xp.array_equal(out.data, repeated.data))
    value = out.data
    if value.size >= 4096:
        # A generator detached from the backend would repeat itself here.
        following = _call(spec, case, args, dtype)
        ops_backend.set_seed(_SEED + 1)
        reseeded = _call(spec, case, args, dtype)
        assert not bool(xp.array_equal(value, following.data))
        assert not bool(xp.array_equal(value, reseeded.data))

    if spec.name == "multinomial":
        count = case.kwargs.get("num_samples", 1)
        assert out.shape == (args[0].shape[0], count)
        assert out.dtype == np.int64
        assert not out.requires_grad
        assert bool(xp.all((0 <= value) & (value < args[0].shape[1])))
        if case.name in {"categorical", "weights"}:
            assert bool(xp.all(value[1] == 2))
            assert bool(xp.all(value[0] < 2))
            assert abs(float((value[0] == 0).mean()) - 0.25) < 0.04
        return

    assert out.dtype == dtype
    if spec.name == "dropout":
        source, keep_prob = args
        assert out.shape == source.shape
        assert out.requires_grad
        if not case.kwargs.get("training", True) or keep_prob == 1:
            assert bool(xp.array_equal(value, source.data))
        else:
            scaled = source.data / keep_prob
            assert bool(xp.all((value == 0) | xp.isclose(value, scaled)))
        if case.name == "statistics":
            assert abs(float((value != 0).mean()) - keep_prob) < 0.04
            assert abs(float(value.mean()) - 1.0) < 0.10
        return

    assert out.shape == args[0]
    assert not out.requires_grad
    if spec.name == "random_normal":
        if out.ndim != 2 or not value.size:
            assert bool(xp.all(xp.isfinite(value)))
            return
        assert abs(float(value.mean())) < 0.07
        assert abs(float(value.var()) - 1.0) < 0.10
    else:
        low = case.kwargs.get("low", -1.0)
        high = case.kwargs.get("high", 1.0)
        assert bool(xp.all((low <= value) & (value < high)))
        if not value.size:
            return
        unit = (value - low) / (high - low)
        assert abs(float(unit.mean()) - 0.5) < 0.025
        assert abs(float(unit.var()) - 1 / 12) < 0.012


def _tensor(backend, value, dtype, *, grad=False):
    from lunarlearn.core.tensor.tensor import Tensor

    return Tensor(backend.xp.array(value, dtype=dtype), dtype=dtype, requires_grad=grad)


@pytest.mark.parametrize("name", ["sigmoid", "softmax", "log_softmax", "log_sigmoid"])
@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.bool_])
def test_activations_promote_integral_inputs(ops_backend, name, dtype):
    from lunarlearn.core.tensor import ops

    values = np.array([[0, 1, 3], [2, 0, 1]]).astype(dtype)
    out = getattr(ops, name)(_tensor(ops_backend, values, dtype))
    logits = torch.tensor(values.astype(np.float64))
    kwargs = {"dim": -1} if "softmax" in name else {}
    _assert_output(ops_backend, out, _SPECS[name].torch_op(logits, **kwargs))


_SIGMOID_POINTS = [(np.float32, x) for x in (-80, -20, -10, 10, 20, 80)] + [
    (np.float64, -40),
    (np.float64, 40),
]
_SIGMOID_TAIL_XFAIL = pytest.mark.xfail(strict=True, reason="K-185", raises=AssertionError)
# CUDA may flush subnormal float32 exponentials to zero.
_SIGMOID_SUBNORMAL = (
    [pytest.param(np.float32, x, marks=_SIGMOID_TAIL_XFAIL) for x in (-90, 90)]
    if OPS_DEVICE == "cpu"
    else []
)


@pytest.mark.parametrize(
    ("dtype", "x"),
    # Only the negative tail has a subnormal forward value.
    _SIGMOID_POINTS + _SIGMOID_SUBNORMAL[:1],
)
def test_sigmoid_tail_value(ops_backend, dtype, x):
    from lunarlearn.core.tensor import ops

    values = np.array([x], dtype=np.float64)
    expected = (1 / (1 + np.exp(-values))).astype(dtype)
    # Overflow is checked independently in test_sigmoid_does_not_overflow.
    with np.errstate(over="ignore"):
        actual = ops.sigmoid(_tensor(ops_backend, values, dtype))
    assert actual.dtype == dtype
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    assert_close_torch(actual, expected, rtol=rtol, atol=0)


@pytest.mark.parametrize(
    ("dtype", "x"),
    [
        pytest.param(dtype, x, marks=_SIGMOID_TAIL_XFAIL if x in {10, 20, 40, 80} else ())
        for dtype, x in _SIGMOID_POINTS
    ]
    + _SIGMOID_SUBNORMAL,
)
def test_sigmoid_tail_gradient(ops_backend, dtype, x):
    from lunarlearn.core.tensor import ops

    values = np.array([x], dtype=np.float64)
    z = np.exp(-np.abs(values))
    expected = (z / (1 + z) ** 2).astype(dtype)
    a = _tensor(ops_backend, values, dtype, grad=True)
    with np.errstate(over="ignore"):
        ops.sigmoid(a).backward(ops_backend.xp.ones_like(a.data))
    assert a.grad.dtype == dtype
    rtol = 1e-5 if dtype is np.float32 else 1e-12
    assert_close_torch(a.grad, expected, rtol=rtol, atol=0)


if OPS_DEVICE == "cpu":

    @pytest.mark.parametrize(
        ("dtype", "x"),
        [
            pytest.param(
                dtype,
                x,
                marks=pytest.mark.xfail(
                    strict=True, reason="K-185", raises=FloatingPointError
                )
                if x == -1000 or (dtype is np.float32 and x == -90)
                else (),
            )
            for dtype in _DTYPES
            for x in (-1000, -90, 90, 1000)
        ],
    )
    def test_sigmoid_does_not_overflow(ops_backend, dtype, x):
        from lunarlearn.core.tensor import ops

        a = _tensor(ops_backend, [x], dtype, grad=True)
        with np.errstate(over="raise"):
            ops.sigmoid(a).backward(ops_backend.xp.ones_like(a.data))


def test_class_losses_promote_integral_scores(ops_backend):
    from lunarlearn.core.tensor import ops

    scores = np.array([[-1, -2, -3], [-2, 0, -1]])
    labels = np.array([0, 2])
    for name in ("nll_loss", "cross_entropy"):
        args = [_tensor(ops_backend, value, np.int64) for value in (scores, labels)]
        expected = _SPECS[name].torch_op(
            torch.tensor(scores, dtype=torch.float64), torch.tensor(labels)
        )
        _assert_output(ops_backend, getattr(ops, name)(*args), expected)


@pytest.mark.parametrize(
    "name",
    [
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "binary_cross_entropy_dice",
        "focal",
    ],
)
@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int64])
def test_binary_losses_accept_mask_targets(ops_backend, name, dtype):
    from lunarlearn.core.tensor import ops

    values = np.array([[0.3, 0.6], [0.2, 0.9]])
    mask = np.array([[1, 0], [1, 1]])
    a = _tensor(ops_backend, values, np.float64, grad=True)
    actual = getattr(ops, name)(a, _tensor(ops_backend, mask, dtype))
    actual.backward()

    spec = _SPECS[name]
    case = spec.inputs()[0]
    ref = torch.tensor(values, requires_grad=True)
    target = torch.tensor(mask, dtype=torch.float64)
    expected = _reference(spec, case, (ref, target), np.float64)
    expected.backward()
    _assert_output(ops_backend, actual, expected)
    assert_close_torch(a.grad, ref.grad)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_binary_cross_entropy_saturated_probabilities(ops_backend, dtype):
    from lunarlearn.core.tensor import ops

    # The clipped probability epsilon = 1e-15 bounds each term by -log(1e-15).
    bound = -np.log(1e-15)
    for labels, loss in (([0.0, 1.0], 0.0), ([1.0, 0.0], bound)):
        a = _tensor(ops_backend, [0.0, 1.0], dtype, grad=True)
        target = _tensor(ops_backend, labels, dtype, grad=True)
        out = ops.binary_cross_entropy(a, target)
        out.backward()
        assert out.dtype == dtype
        assert_close_torch(out, np.array(loss, dtype=dtype))
        # Clipping stops the gradient of a. dL/dt = (log(1 - p) - log(p)) / N.
        assert_close_torch(a.grad, np.zeros(2, dtype=dtype))
        assert_close_torch(target.grad, np.array([bound / 2, -bound / 2], dtype=dtype))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("gamma", [0.0, 0.5, 2.0])
def test_focal_saturated_logits(ops_backend, dtype, gamma):
    from lunarlearn.core.tensor import ops

    # A confident correct logit has bce = 0 and no gradient. For a confident wrong
    # one the modulating factor is 1, leaving bce = |x| with derivative sign(x).
    a = _tensor(ops_backend, [1000.0, -1000.0, 1000.0, -1000.0], dtype, grad=True)
    target = _tensor(ops_backend, [1.0, 0.0, 0.0, 1.0], dtype)
    out = ops.focal(a, target, gamma=gamma)
    out.backward()
    assert_close_torch(out, np.array(500.0, dtype=dtype))
    assert_close_torch(a.grad, np.array([0.0, 0.0, 0.25, -0.25], dtype=dtype))


@pytest.mark.parametrize("name", ["nll_loss", "cross_entropy"])
@pytest.mark.parametrize(
    ("shape", "labels"),
    [
        ((3, 2), (1,)),
        ((3, 2), (3, 1)),
        ((2, 3, 4), (2, 1)),
        ((2, 3, 4), (1, 4)),
        ((2, 3, 4), (2,)),
        ((3,), (3,)),
    ],
)
def test_class_losses_reject_mismatched_targets(ops_backend, name, shape, labels):
    from lunarlearn.core.tensor import ops

    scores = _tensor(ops_backend, np.zeros(shape), np.float64)
    target = _tensor(ops_backend, np.zeros(labels), np.int64)
    kwargs = {"axis": 1 % len(shape)} if name == "cross_entropy" else {}
    with pytest.raises(ValueError, match="target"):
        getattr(ops, name)(scores, target, **kwargs)


_CLASS_COUNT = 3
_LABEL_RANGE_XFAIL = pytest.mark.xfail(
    strict=True, reason="K-192", raises=(IndexError, pytest.fail.Exception)
)


@pytest.mark.parametrize(
    ("name", "spatial", "axis"),
    [
        pytest.param("nll_loss", (), 1, id="nll_loss-matrix"),
        pytest.param("nll_loss", (4,), 1, id="nll_loss-spatial"),
        pytest.param("cross_entropy", (), 1, id="cross_entropy-matrix"),
        pytest.param("cross_entropy", (4,), 1, id="cross_entropy-spatial"),
        pytest.param("cross_entropy", (4,), 2, id="cross_entropy-spatial-last-axis"),
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param(None, id="valid"),
        pytest.param(-1, marks=_LABEL_RANGE_XFAIL),
        pytest.param(-100, marks=_LABEL_RANGE_XFAIL),
        pytest.param(_CLASS_COUNT, id="C", marks=_LABEL_RANGE_XFAIL),
    ],
)
def test_class_loss_label_range(ops_backend, name, spatial, axis, invalid):
    logits = np.random.default_rng(0).normal(size=(2, _CLASS_COUNT, *spatial))
    edges = np.array([0, _CLASS_COUNT - 1], dtype=np.int64)
    labels = np.resize(edges, (2, *spatial))
    if invalid is not None:
        labels.flat[-1] = invalid
    if name == "nll_loss":
        scores = F.log_softmax(to_torch(logits), dim=1).numpy()
        kwargs = {}
    else:
        scores = np.moveaxis(logits, 1, axis)
        kwargs = {"axis": axis}

    spec = _SPECS[name]
    case = InputCase("label-range", (scores, labels), kwargs)
    dtype = np.float64
    args = _lunar_inputs(ops_backend, spec, case, dtype)
    if invalid is None:
        refs = _torch_inputs(spec, case, dtype)
        expected = _reference(spec, case, refs, dtype)
        _assert_output(ops_backend, _call(spec, case, args), expected)
        return

    with pytest.raises(ValueError) as exc_info:
        _call(spec, case, args)
    message = str(exc_info.value)
    allowed = re.search(
        rf"\[\s*0\s*,\s*(?:{_CLASS_COUNT}\s*\)|{_CLASS_COUNT - 1}\s*\])"
        rf"|\b0\s*(?:\.\.|to)\s*{_CLASS_COUNT - 1}\b",
        message,
    )
    assert allowed is not None, message
    # The upper bound in [0, C) does not identify a bad label equal to C.
    outside_range = message[: allowed.start()] + " " + message[allowed.end() :]
    assert re.search(rf"(?<![\d.+-]){invalid}(?!\d|\.\d)", outside_range), message


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("keep_prob", [0.0, -0.1, 1.5, float("nan")])
def test_dropout_rejects_invalid_keep_prob(ops_backend, keep_prob, training):
    from lunarlearn.core.tensor import ops

    a = _tensor(ops_backend, [1.0, 2.0], np.float64)
    with pytest.raises(ValueError, match="keep_prob"):
        ops.dropout(a, keep_prob, training=training)


@pytest.mark.parametrize("row", [[1.5, -0.5], [0.0, 0.0], [np.nan, 1.0], [np.inf, 1.0]])
def test_multinomial_rejects_invalid_weights(ops_backend, row):
    from lunarlearn.core.tensor import ops

    weights = _tensor(ops_backend, [[0.5, 0.5], row], np.float64)
    with pytest.raises(ValueError, match="row 1"):
        ops.multinomial(weights)


@pytest.mark.gpu
def test_group_d_gpu(tmp_path):
    run_gpu_suite(__file__, tmp_path)
