"""Creation, activations, losses, and random operations on CPU and GPU."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import OPS_DEVICE, run_gpu_suite
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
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
_HOOK_XFAIL = {
    **dict.fromkeys(
        ("sigmoid", "softmax", "log_softmax", "log_sigmoid", "nll_loss"), "K-084"
    ),
    **dict.fromkeys(
        (
            "mean_absolute_error",
            "mean_squared_error",
            "cross_entropy",
            "binary_cross_entropy",
            "binary_cross_entropy_with_logits",
            "dice",
            "binary_cross_entropy_dice",
            "cosine_similarity",
            "focal",
            "huber",
            "kl_divergence",
            "triplet",
            "bbox_iou",
            "iou_loss",
            "dropout",
        ),
        "K-141",
    ),
}


def _xfail_reason(kind, name, case):
    if kind == "hook" and name in _HOOK_XFAIL:
        return _HOOK_XFAIL[name]
    if name in {"elu", "stop_gradient"}:
        return "K-013"
    if name == "full_like":
        return "K-091"
    if name == "dice":
        return "K-011"
    if name == "binary_cross_entropy_dice":
        # A broken Dice call also blocks the BCE+Dice value and gradient.
        return "K-011" if kind == "numeric" else "K-183"
    if name == "binary_cross_entropy_with_logits" or (
        name == "log_sigmoid" and case != "empty"
    ):
        return "K-064"
    if name == "focal":
        if kind == "numeric" or case in {"scalar", "gamma-zero"}:
            return "K-064"
        return "K-180"
    if name == "random_normal":
        return "K-173"
    if name == "random_uniform" and OPS_DEVICE == "cpu":
        return "K-174"
    if name == "multinomial":
        return "K-175"
    if (name, case) in {
        ("nll_loss", "spatial"),
        ("cross_entropy", "spatial-class-last"),
    }:
        return "K-176"
    if name == "cross_entropy" and case == "class-first" and kind != "numeric":
        return "K-177"
    if name == "relu" and case == "zero" and kind in {"backward", "fortran"}:
        return "K-113"
    if (
        name in {"cross_entropy", "log_softmax"}
        and case == "epsilon"
        and kind != "forward"
    ):
        return "K-179"
    if kind != "numeric":
        if name == "binary_cross_entropy":
            return "K-178"
        if name == "huber" and case != "default":
            return "K-181"
        if name == "cosine_similarity" and case == "epsilon":
            return "K-182"
    return None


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
            reason = _xfail_reason(kind, spec.name, case.name)
            marks = pytest.mark.xfail(strict=True, reason=reason) if reason else ()
            for dtype in _DTYPES if typed else (None,):
                args = (spec, case)
                test_id = f"{spec.name}-{case.name}"
                if dtype is not None:
                    args += (dtype,)
                    test_id += f"-{dtype.__name__}"
                yield pytest.param(*args, id=test_id, marks=marks)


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


def _assert_backward(backend, spec, case, dtype, *, order="C", hook=False):
    args = _lunar_inputs(backend, spec, case, dtype, grad=True, order=order)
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

        args[spec.grad_args[0]].register_activation_hook(replace)

    actual = _call(spec, case, args, dtype)
    if hook:
        assert len(originals) == 1
        _assert_output(backend, originals[0], expected)
        expected = expected * 0.7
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

    if spec.name == "multinomial":
        count = case.kwargs.get("num_samples", 1)
        assert out.shape == (args[0].shape[0], count)
        assert out.dtype == np.int64
        assert not out.requires_grad
        assert bool(xp.all((0 <= value) & (value < args[0].shape[1])))
        if case.name == "categorical":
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


@pytest.mark.gpu
def test_group_d_gpu(tmp_path):
    run_gpu_suite(__file__, tmp_path)
