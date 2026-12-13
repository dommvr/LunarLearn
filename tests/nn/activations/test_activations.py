"""Activation values and vector-Jacobian products against PyTorch."""

from functools import partial

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.nn.activations import ACTIVATIONS, get_activation
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch


_VALUES = [[-3.0, 0.4, 7.0], [1.2, -0.75, 4.5]]
_REFERENCES = {
    "None": torch.nn.Identity(),
    "linear": torch.nn.Identity(),
    "sigmoid": torch.sigmoid,
    "relu": F.relu,
    "leaky_relu": F.leaky_relu,
    "relu6": F.relu6,
    "tanh": torch.tanh,
    "softmax": partial(F.softmax, dim=-1),
    "log_softmax": partial(F.log_softmax, dim=-1),
    "swish": F.silu,
    "mish": F.mish,
    "gelu": partial(F.gelu, approximate="tanh"),
    "softplus": F.softplus,
    "elu": F.elu,
    "selu": F.selu,
}
_CASES = [
    pytest.param(name, {}, reference, id=name)
    for name, reference in _REFERENCES.items()
]
_CASES += [
    pytest.param("gelu", {"approximate": False}, F.gelu, id="gelu-exact"),
    pytest.param(
        "leaky_relu", {"alpha": 0.25}, partial(F.leaky_relu, negative_slope=0.25),
        id="leaky_relu-alpha",
    ),
    pytest.param("elu", {"alpha": 0.4}, partial(F.elu, alpha=0.4), id="elu-alpha"),
    pytest.param("softmax", {"axis": 0}, partial(F.softmax, dim=0), id="softmax-axis0"),
    pytest.param(
        "log_softmax", {"axis": 0}, partial(F.log_softmax, dim=0), id="log_softmax-axis0",
    ),
]


def _assert_activation(backend, fn, reference, values, *, device=None):
    from lunarlearn.core import Tensor

    x = Tensor(values, requires_grad=True, device=device)
    assert x.device == (backend.get_device() if device is None else device)
    xp = backend.get_array_module(x.data)
    ref_x = to_torch(values, requires_grad=True)
    upstream = np.random.default_rng(42).standard_normal(values.shape).astype(values.dtype)
    out, ref_out = fn(x), reference(ref_x)
    assert out.device == x.device
    out.backward(xp.asarray(upstream))
    ref_out.backward(to_torch(upstream))

    assert x.grad is not None, "Backward produced no input gradient"
    for array in (out.data, x.grad):
        assert isinstance(array, xp.ndarray)
        assert array.dtype == values.dtype
        assert xp.isfinite(array).all()
    assert_close_torch(out, ref_out)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name,kwargs,reference", _CASES)
def test_activation_matches_torch(ops_backend, dtype, name, kwargs, reference):
    ops_backend.set_dtype(dtype)
    _assert_activation(
        ops_backend, partial(ACTIVATIONS[name], **kwargs), reference, np.array(_VALUES, dtype=dtype),
    )


@pytest.mark.parametrize("name,kwargs", [
    pytest.param(*case.values[:2], id=case.id, marks=case.marks) for case in _CASES
])
def test_activation_finite_differences(lunar, name, kwargs):
    check_grad(partial(ACTIVATIONS[name], **kwargs), [np.array(_VALUES)])


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("name,values", [
    pytest.param("relu", [0.0], id="relu-zero"),
    pytest.param("relu6", [0.0], id="relu6-zero"),
    pytest.param("relu6", [6.0], id="relu6-six"),
])
def test_relu_gradient_at_boundary(ops_backend, name, values):
    _assert_activation(ops_backend, ACTIVATIONS[name], _REFERENCES[name], np.array(values))


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("name,reference", [
    ("leaky_relu", partial(F.leaky_relu, negative_slope=0.25)),
    ("elu", partial(F.elu, alpha=0.25)),
])
def test_alpha_sets_gradient_at_zero(ops_backend, name, reference):
    _assert_activation(ops_backend, partial(ACTIVATIONS[name], alpha=0.25), reference, np.array([0.0]))


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("dtype,extreme", [("float32", 100.0), ("float64", 1000.0)])
@pytest.mark.parametrize("name,kwargs,reference", _CASES)
def test_activation_extremes(ops_backend, dtype, extreme, name, kwargs, reference):
    ops_backend.set_dtype(dtype)
    # Separate mixed-sign groups and ties exercise both normalization and its VJP.
    values = np.array([[-extreme, extreme, 0.5], [extreme, -extreme, extreme]], dtype=dtype)
    _assert_activation(ops_backend, partial(ACTIVATIONS[name], **kwargs), reference, values)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_normalization_along_singleton_axis(ops_backend, name):
    _assert_activation(ops_backend, ACTIVATIONS[name], _REFERENCES[name], np.array([[-2.0], [3.0]]))


@pytest.mark.parametrize("ops_backend", [pytest.param("gpu", marks=pytest.mark.gpu)], indirect=True)
@pytest.mark.parametrize("name,kwargs,reference,values", [
    pytest.param("relu6", {}, F.relu6, _VALUES, id="relu6"),
    pytest.param("gelu", {"approximate": False}, F.gelu, _VALUES, id="gelu-exact"),
    pytest.param("softmax", {"axis": 0}, partial(F.softmax, dim=0), _VALUES, id="softmax-axis0"),
    pytest.param(
        "sigmoid", {}, torch.sigmoid, [-1000.0, 1000.0],
        id="sigmoid-extremes",
    ),
])
def test_activation_on_gpu(ops_backend, name, kwargs, reference, values):
    _assert_activation(ops_backend, partial(ACTIVATIONS[name], **kwargs), reference, np.array(values))


@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.gpu
@pytest.mark.parametrize("name,kwargs,reference", [
    pytest.param(*case.values, id=case.id, marks=pytest.mark.xfail(strict=True, reason="K-316"))
    if case.values[0] == "leaky_relu" else case
    for case in _CASES
])
def test_activation_keeps_cpu_tensor_on_cpu(ops_backend, name, kwargs, reference):
    _assert_activation(
        ops_backend, partial(ACTIVATIONS[name], **kwargs), reference, np.array(_VALUES), device="cpu",
    )


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("name,kwargs,reference", [
    pytest.param(*case.values, id=case.id, marks=pytest.mark.xfail(strict=True, reason="K-314"))
    if case.values[0] in {"leaky_relu", "swish", "mish", "gelu", "softplus", "selu"} else case
    for case in _CASES
    if case.values[0] not in {"linear", "None"}
])
def test_activation_hook_observes_and_replaces_final_output(ops_backend, name, kwargs, reference):
    values = np.array(_VALUES)
    seen = []

    def halve(out):
        seen.append(out.numpy().copy())
        return out * 0.5

    def activation_with_hook(x):
        x.register_activation_hook(halve)
        return ACTIVATIONS[name](x, **kwargs)

    _assert_activation(ops_backend, activation_with_hook, lambda x: reference(x) * 0.5, values)
    assert len(seen) == 1
    assert_close_torch(seen[0], reference(to_torch(values)))


def test_linear_returns_input_without_calling_activation_hook(lunar):
    x = lunar.Tensor(np.array(_VALUES), requires_grad=True)
    seen = []
    x.register_activation_hook(seen.append)

    assert ACTIVATIONS["linear"](x) is x
    assert seen == []


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("form", ["direct", "captured", "two_inputs"])
def test_linear_propagates_through_checkpoint(ops_backend, form):
    from lunarlearn.core import Tensor
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.activations import linear

    values = np.array([[-1.2, 0.75], [2.4, -0.5]])
    x = Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    upstream = np.array([[0.5, -0.25], [-2.0, 1.5]])

    if form == "direct":
        out, ref_out = checkpoint(linear, x), ref_x
    elif form == "captured":
        out, ref_out = checkpoint(lambda: 2 * linear(x)), 2 * ref_x
    else:
        y = Tensor(-values, requires_grad=True)
        ref_y = to_torch(-values, requires_grad=True)
        out, ref_out = checkpoint(lambda: linear(x) + y), ref_x + ref_y

    assert_close_torch(out, ref_out)
    out.backward(ops_backend.xp.asarray(upstream))
    ref_out.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref_x.grad)
    if form == "two_inputs":
        assert_close_torch(y.grad, ref_y.grad)


def test_activation_reference_table_covers_registry():
    assert set(_REFERENCES) == set(ACTIVATIONS)


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_get_activation_by_name(name):
    assert get_activation(name) is ACTIVATIONS[name]


def test_get_activation_none():
    from lunarlearn.nn.activations import linear

    assert get_activation(None) is linear


def test_get_activation_custom_function():
    def square(x):
        return x * x

    assert get_activation(square) is square


@pytest.mark.parametrize("name,error", [("missing_activation", ValueError), (42, TypeError)])
def test_get_activation_rejects_invalid_input(name, error):
    with pytest.raises(error):
        get_activation(name)


def test_relu6_is_importable_from_activations():
    from lunarlearn.nn.activations import relu6

    assert relu6 is ACTIVATIONS["relu6"]
