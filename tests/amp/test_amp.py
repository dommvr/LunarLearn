"""AMP dispatch, activation hooks and runtime settings."""

import numpy as np
import pytest

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch


@pytest.fixture
def amp(lunar, monkeypatch):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    return amp


def test_loss_scaler_uses_initial_scale_at_first_access(lunar):
    from lunarlearn.amp.amp import _AmpState
    from lunarlearn.core.backend import backend

    backend.set_scaling_factor(128)
    state = _AmpState()
    backend.set_scaling_factor(512)

    scaler = state.scaler
    assert scaler.scale == 512

    backend.set_scaling_factor(256)
    assert state.scaler is scaler
    assert state.scaler.scale == 512


@pytest.mark.parametrize("mixed,enabled", [(False, True), (True, False)])
def test_autocast_requires_both_flags(lunar, ops_backend, amp, mixed, enabled):
    lunar.set_mixed_precision(mixed)
    x = lunar.Tensor([1 + 2**-30], requires_grad=True)
    with amp.autocast(enabled=enabled):
        out = lunar.ops.neg(x)
    assert out.dtype == np.float64
    assert out.data.item() == -(1 + 2**-30)
    assert amp.scale_loss(out) is out
    out.backward()
    assert x.grad.dtype == np.float64
    assert x.grad.item() == -1


@pytest.fixture
def gpu_amp(lunar, gpu, amp):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    return amp


@pytest.mark.gpu
@pytest.mark.parametrize("name,source,compute,result", [
    ("neg", "float32", "float16", "float16"),
    ("relu", "float32", "float16", "float16"),
    ("matmul", "float32", "float16", "float16"),
    ("multiply", "float32", "float16", "float16"),
    ("exp", "float16", "float32", "float32"),
    ("divide", "float16", "float32", "float32"),
    ("sum", "float16", "float32", "float16"),
    ("softmax", "float16", "float32", "float16"),
    ("mean", "float32", "float32", "float32"),
    ("unknown_op", "float16", "float32", "float32"),
])
def test_dispatch_compute_and_return_types(lunar, gpu_amp, name, source, compute, result):
    # Probe the policy independently of the kernel and any cast on return.
    x = lunar.Tensor([1.25], dtype=source, requires_grad=True)

    def identity(value):
        assert value.dtype == np.dtype(compute)
        return value

    with gpu_amp.autocast():
        out = gpu_amp.dispatch_amp(name, identity, x)
    assert out.dtype == np.dtype(result)
    assert out.data.item() == 1.25
    out.backward()
    assert x.grad.dtype == np.dtype(source)
    assert x.grad.item() == 1


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-235")
def test_nested_autocast_restores_outer_policy_after_exception(lunar, gpu_amp):
    x = lunar.Tensor([1.0])
    with gpu_amp.autocast():
        assert (-x).dtype == np.float16
        with gpu_amp.autocast(dtype=np.float32):
            assert (-x).dtype == np.float32
        with pytest.raises(ValueError, match="inner"):
            with gpu_amp.autocast(enabled=False):
                assert (-x).dtype == np.float32
                raise ValueError("inner")
        assert (-x).dtype == np.float16
    assert (-x).dtype == np.float32
    # Training scales the loss after leaving the forward context.
    assert gpu_amp.scale_loss(x).data.item() == gpu_amp.STATE.scaler.scale


@pytest.mark.gpu
@pytest.mark.parametrize("name,source,compute", [
    pytest.param("neg", "float32", "float16",
                 marks=pytest.mark.xfail(strict=True, reason="K-193")),
    pytest.param("var", "float16", "float32",
                 marks=pytest.mark.xfail(strict=True, reason="K-193")),
    ("var", "float32", "float32"),
    pytest.param("add", "float32", "float16",
                 marks=pytest.mark.xfail(strict=True, reason="K-193")),
])
def test_activation_hook_on_final_result(lunar, gpu_amp, monkeypatch, name, source, compute):
    values = np.array([-2, 0, 1, 5], dtype=source)
    other = np.array([0.5], dtype=np.float16)
    if name == "neg":
        raw, derivative = -values, -np.ones_like(values)
    elif name == "var":
        raw = values.var()
        derivative = 2 * (values - values.mean()) / values.size
    else:
        raw, derivative = values + other, np.ones_like(values)

    # A reduction can return float16 even though the kernel takes float32.
    implementation = getattr(lunar.ops, f"_{name}_impl")
    received = []

    def record_inputs(*args, **kwargs):
        received.append(tuple(arg.dtype for arg in args))
        return implementation(*args, **kwargs)

    monkeypatch.setattr(lunar.ops, f"_{name}_impl", record_inputs)

    def run(enabled):
        x = lunar.Tensor(values, dtype=source, requires_grad=True)
        args = [x]
        seen = []
        if name == "add":
            args.append(lunar.Tensor(other, dtype=np.float16, requires_grad=True))
            args[1].register_activation_hook(lambda out: seen.append(out.numpy()))

        def triple(out):
            seen.append(out.numpy())
            return out * 3

        x.register_activation_hook(triple)
        with gpu_amp.autocast(enabled=enabled):
            out = getattr(lunar.ops, name)(*args)
        expected = (np.dtype(compute if enabled else source),)
        if name == "add":
            expected += (np.dtype("float16"),)
        assert received == [expected]
        received.clear()
        assert len(seen) == len(args)
        assert_close_torch(seen[0], raw)
        if name == "add":
            # The uncast second operand sees the first hook's replacement.
            assert_close_torch(seen[1], 3 * raw)
        out.sum().backward()
        assert x.grad.dtype == np.dtype(source)
        assert_close_torch(x.grad, 3 * derivative)
        if name == "add":
            assert args[1].grad.dtype == np.float16
            assert args[1].grad.item() == 3 * values.size
        assert_close_torch(out, 3 * raw)
        return out, x.grad

    reference = run(False)
    actual = run(True)
    for result, baseline in zip(actual, reference, strict=True):
        assert_close_torch(result, baseline, rtol=np.finfo(np.float16).eps, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["add", "stack"])
@pytest.mark.xfail(strict=True, reason="K-193")
def test_repeated_operand_supplies_one_hook_and_two_gradients(lunar, gpu_amp, name):
    x = lunar.Tensor([2.0], requires_grad=True)
    calls = []

    def triple(out):
        calls.append(out.dtype)
        return out * 3

    x.register_activation_hook(triple)
    with gpu_amp.autocast():
        out = lunar.ops.add(x, x) if name == "add" else lunar.ops.stack([x, x])
    assert calls == [np.float16]
    assert out.sum().data.item() == 12
    out.sum().backward()
    assert x.grad.item() == 6


@pytest.mark.gpu
def test_public_astype_does_not_inherit_activation_hooks(lunar, gpu_amp):
    x = lunar.Tensor([2.0], requires_grad=True)
    x.register_activation_hook(lambda out: out * 3)
    with gpu_amp.autocast():
        out = -x.astype("float16")
    assert out.data.item() == -2
    out.backward()
    assert x.grad.item() == -1


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-236")
def test_variance_keeps_intermediate_squares_in_float32(lunar, gpu_amp):
    # 300**2 exceeds the largest finite float16, even though 300 fits.
    x = lunar.Tensor([-300.0, 300.0], requires_grad=True)
    with gpu_amp.autocast():
        out = lunar.ops.var(x)
    assert out.dtype == np.float32
    assert out.data.item() == 300**2
    out.backward()
    assert_close_torch(x.grad, [-300.0, 300.0])


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-237")
def test_gather_keeps_integer_indices(lunar, gpu_amp):
    x = lunar.Tensor([2.0, 4.0], requires_grad=True)
    index = lunar.Tensor([1, 1, 0], dtype=np.int64)
    with gpu_amp.autocast():
        gathered = lunar.ops.gather(x, 0, index)
    assert gathered.dtype == np.float16
    assert_close_torch(gathered, [4.0, 4.0, 2.0])
    gathered.sum().backward()
    assert_close_torch(x.grad, [1.0, 2.0])


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-237")
def test_mask_reductions_preserve_count_and_fraction_types(lunar, gpu_amp):
    mask = lunar.Tensor([True, False, True], dtype=bool)
    with gpu_amp.autocast():
        count = mask.sum()
        fraction = mask.mean()
    assert count.dtype == np.int64
    assert count.data.item() == 2
    assert fraction.dtype == np.float32
    assert fraction.data.item() == np.float32(2 / 3)
