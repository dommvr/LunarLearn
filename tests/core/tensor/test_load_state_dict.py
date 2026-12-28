"""State arrays follow the destination dtype and device, including saved gradients."""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import _as_numpy


def _target(kind, dtype):
    from lunarlearn.core import Parameter, Tensor
    from lunarlearn.core.backend import backend

    if kind == "Parameter":
        backend.set_dtype(dtype)
        return Parameter(np.zeros(2)), "master_data", "master_grad"
    return Tensor(np.zeros(2), dtype=dtype), "data", "grad"


@pytest.mark.parametrize("kind", ["Parameter", "Tensor"])
@pytest.mark.parametrize("through_module", [False, True])
@pytest.mark.parametrize("src,dst", [
    ("float32", "float32"),
    ("float64", "float32"),
    ("float32", "float64"),
])
def test_load_state_arrays(ops_backend, kind, through_module, src, dst):
    from lunarlearn.nn import Module

    target, data, grad = _target(kind, dst)
    values = np.array([0.123456789, -2.5], dtype=src)
    gradient = np.array([-1.25, 0.765432198], dtype=src)
    source = np if src != dst else ops_backend.xp
    state = {data: source.array(values), grad: source.array(gradient)}
    if through_module:
        model = Module()
        model.weight = target
        assert model.load_state_dict({"weight": state}) == ([], [])
    else:
        target.load_state_dict(state)

    # PyTorch omits gradients from state_dict, so load the gradient as a
    # second array to exercise exactly the same destination conversion.
    ref = torch.nn.Module()
    ref.register_parameter("weight", torch.nn.Parameter(torch.zeros(2, dtype=getattr(torch, dst))))
    ref.register_buffer("gradient", torch.zeros_like(ref.weight))
    ref.load_state_dict({"weight": torch.from_numpy(values), "gradient": torch.from_numpy(gradient)})
    for key, actual, expected in ((data, target.data, ref.weight), (grad, target.grad, ref.gradient)):
        assert state[key].dtype == np.dtype(src)
        state[key][...] = 42
        assert isinstance(actual, ops_backend.xp.ndarray)
        assert actual.dtype == np.dtype(dst)
        np.testing.assert_array_equal(_as_numpy(actual), expected.detach().numpy())


@pytest.mark.parametrize("strict", [None, True, False], ids=["direct", "strict", "partial"])
@pytest.mark.parametrize("kind,dst,src", [
    ("Tensor", "int64", "float64"),
    ("Tensor", "float32", "complex64"),
    ("Parameter", "float32", "complex64"),
])
@pytest.mark.parametrize("bad_grad", [False, True], ids=["data", "grad"])
def test_invalid_cast_is_atomic(ops_backend, strict, kind, dst, src, bad_grad):
    from lunarlearn.core import Parameter
    from lunarlearn.nn import Module

    target, data, grad = _target(kind, dst)
    xp = ops_backend.xp
    target.grad = xp.full(2, 3, dtype=dst)
    state = {data: xp.full(2, 7, dtype=dst), grad: xp.full(2, 8, dtype=dst)}
    field = grad if bad_grad else data
    state[field] = xp.array([1.7, 2j if src == "complex64" else -2.5], dtype=src)

    model = Module()
    model.first = Parameter(np.ones(2))
    model.child = Module()
    model.child.weight = target
    snapshot = {"first": {"master_data": xp.full(2, 9.0)}, "child": {"weight": state}}
    prefix = kind if strict is None else "child.weight"
    with pytest.raises(ValueError) as error:
        if strict is None:
            target.load_state_dict(state)
        else:
            model.load_state_dict(snapshot, strict=strict)

    np.testing.assert_array_equal(_as_numpy(model.first.data), [1, 1])
    np.testing.assert_array_equal(_as_numpy(target.data), [0, 0])
    np.testing.assert_array_equal(_as_numpy(target.grad), [3, 3])
    for detail in (f"{prefix}.{field}", src, dst):
        assert detail in str(error.value)


@pytest.mark.parametrize("kind,src,dst", [
    ("Tensor", "int64", "float16"),
    ("Tensor", "float64", "float16"),
    ("Tensor", "bool", "int32"),
    ("Tensor", "float32", "complex64"),
    ("Tensor", "complex128", "complex64"),
    ("Parameter", "int32", "float32"),
    ("Parameter", "float16", "float64"),
])
def test_same_kind_casts_are_loaded(ops_backend, kind, src, dst):
    # NumPy's same_kind rule allows these casts, also to a narrower type of the same kind.
    target, data, grad = _target(kind, dst)
    values = np.array([3, 0], dtype=src)
    gradient = np.array([1, 2], dtype=src)
    if np.dtype(src).kind == "c":
        values = values + np.array([0.5j, -2j], dtype=src)
    target.load_state_dict({data: values, grad: gradient})

    for actual, saved in ((target.data, values), (target.grad, gradient)):
        expected = torch.from_numpy(saved).to(getattr(torch, dst)).numpy()
        assert isinstance(actual, ops_backend.xp.ndarray)
        assert actual.dtype == np.dtype(dst)
        np.testing.assert_array_equal(_as_numpy(actual), expected)
