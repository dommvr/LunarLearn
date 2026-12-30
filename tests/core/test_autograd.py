"""Vector-Jacobian products without accumulating gradients."""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def test_multiple_outputs_and_intermediate_inputs(lunar, ops_backend):
    x = lunar.Tensor([2., -3.], requires_grad=True)
    w = lunar.Parameter([0.25, 0.5])
    u = lunar.Tensor([0.5, -1.], requires_grad=True)
    h = x * w.to_compute()
    h.retain_grad()
    y = h * h
    tx, tw, tu = (to_torch(t.data, requires_grad=True) for t in (x, w, u))
    th = tx * tw
    ty = th * th
    expected = torch.autograd.grad((ty, th.sum(), ty), (th, tx, tw, tx, ty), (tu, None, tu))
    x.grad = old = ops_backend.xp.ones_like(x.data)
    result = lunar.autograd.grad([y, h.sum(), y], (h, x, w, x, y), [u, None, u.data])
    assert isinstance(result, tuple)
    for actual, ref in zip(result, expected, strict=True):
        assert_close_torch(actual.data, ref)
        assert not actual.requires_grad
    assert x.grad is old
    assert_close_torch(x.grad, torch.ones_like(tx))
    assert h.grad is w.grad is u.grad is y.grad is None


def test_python_scalar_seed(lunar, ops_backend):
    x = lunar.Tensor(1., requires_grad=True)
    with pytest.raises(TypeError, match="grad_outputs.*array.*Tensor.*float"):
        lunar.autograd.grad(x * x, x, grad_outputs=1.0)


def test_only_intermediate_input(lunar, ops_backend):
    x = lunar.Tensor(2., requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    h, th = x * x, tx * tx
    calls = []
    x.register_grad_hook(calls.append)
    expected, = torch.autograd.grad(th ** 3, th)
    for create in (True, False):
        actual, = lunar.autograd.grad(h ** 3, h, create_graph=create)
        assert_close_torch(actual, expected)
        assert not calls
        assert x.grad is h.grad is None


def test_unused_and_retain_graph(lunar, ops_backend):
    x = lunar.Parameter([2.])
    z = lunar.Tensor([1.], requires_grad=True)
    y = x.master ** 3
    tx = to_torch(x.data, requires_grad=True)
    expected, = torch.autograd.grad(tx ** 3, tx)
    for retain in (True, False):
        dx, dz = lunar.autograd.grad(y, [x, z], allow_unused=True, retain_graph=retain)
        assert_close_torch(dx.data, expected)
        assert dz is None
    with pytest.raises(RuntimeError, match="released"):
        lunar.autograd.grad(y, x)
    identity, = lunar.autograd.grad(x, x)
    assert_close_torch(identity.data, torch.ones_like(tx))


def test_hooks_on_selected_paths_and_checkpoint(lunar, ops_backend):
    from lunarlearn.core.tensor import checkpoint

    calls = []
    x = lunar.Tensor([2.], requires_grad=True)
    z = lunar.Tensor([1.], requires_grad=True)
    h = checkpoint(lambda a: a * a, x)
    h.register_grad_hook(lambda g: calls.append("h") or g * 2)
    x.register_grad_hook(lambda g: calls.append("x") or g * 3)
    z.register_grad_hook(lambda g: calls.append("z"))
    dx, = lunar.autograd.grad((h + z, h * 2), x)
    assert calls == ["h", "x"]
    # (1 + 2) * hook(h) * 2x * hook(x)
    assert_close_torch(dx.data, torch.tensor([72.], dtype=torch.float64))
    assert h.grad is x.grad is z.grad is None


@pytest.mark.parametrize("error", ["input", "output", "unused", "missing", "shape", "count",
                                   "complex", "seed", "released"])
def test_validate_before_hooks(lunar, error):
    x = lunar.Tensor([1., 2.], requires_grad=True)
    y = x * x
    if error == "released":
        lunar.autograd.grad(y.sum(), x)
    calls = []
    y.register_grad_hook(calls.append)
    other = lunar.Tensor([1.], requires_grad=error != "input")
    with pytest.raises(RuntimeError):
        if error in ("input", "unused"):
            lunar.autograd.grad(y.sum(), (x, other))
        elif error == "output":
            lunar.autograd.grad([y.sum(), other.detach()], x)
        elif error == "complex":
            lunar.autograd.grad(lunar.ops.abs(y.astype("complex128")).sum(), x)
        elif error == "count":
            lunar.autograd.grad([y.sum(), y.sum()], x, [None])
        elif error == "seed":
            lunar.autograd.grad(y, x, np.ones(2, dtype=complex))
        elif error in ("missing", "shape"):
            lunar.autograd.grad(y, x, None if error == "missing" else np.ones(1))
        else:
            lunar.autograd.grad(y.sum(), x)
    assert not calls


@pytest.mark.gpu
def test_grad_output_device(lunar, gpu):
    x = lunar.Tensor([1.], requires_grad=True)
    with pytest.raises(RuntimeError):
        lunar.autograd.grad(x, x, lunar.Tensor([1.], device="gpu"))


def test_checkpoint_forward_and_failure_restore_grads(lunar):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([1.], requires_grad=True)
    x.grad = old = np.array([3.])
    with pytest.raises(RuntimeError, match="requires_grad"):
        checkpoint(lambda a: lunar.autograd.grad(a * a, a)[0], x)

    def fail(g):
        raise ValueError("hook failed")

    def segment(a):
        y = a * a
        y.register_grad_hook(fail)
        return y

    with pytest.raises(ValueError, match="hook failed"):
        lunar.autograd.grad(checkpoint(segment, x), x)
    assert x.grad is old
    np.testing.assert_array_equal(x.grad, [3.])
