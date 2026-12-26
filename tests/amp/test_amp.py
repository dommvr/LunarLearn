"""AMP dispatch, activation hooks and runtime settings."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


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
    ("sin", "float16", "float32", "float32"),
    ("cos", "float16", "float32", "float32"),
    ("divide", "float16", "float32", "float32"),
    pytest.param("sum", "float16", "float32", "float32"),
    pytest.param("softmax", "float16", "float32", "float32"),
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
@pytest.mark.parametrize("name", ["sin", "cos"])
def test_trigonometric_functions_keep_the_phase(lunar, gpu_amp, name):
    # Near 1000 neighboring float16 numbers differ by 0.5 rad, so the result must stay float32
    # and the policy must never cast the angle down.
    values = np.array([1000.3, -513.7], dtype=np.float32)
    x, ref = lunar.Tensor(values, requires_grad=True), to_torch(values, requires_grad=True)
    with gpu_amp.autocast():
        out = getattr(lunar.ops, name)(x)
    expected = getattr(torch, name)(ref)
    out.backward(lunar.ops.ones_like(out).data)
    expected.sum().backward()
    assert out.dtype == np.float32
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.gpu
@pytest.mark.parametrize("name,reference", [
    ("mean", torch.mean),
    ("cross_entropy", F.cross_entropy),
    ("nll_loss", F.nll_loss),
    ("mean_squared_error", F.mse_loss),
])
def test_half_reduction_preserves_scaled_master_gradient(lunar, gpu_amp, name, reference):
    scale = 2**16
    lunar.set_scaling_factor(scale)
    # Four samples keep |dL/dx| below 1, so S * dL/dx still fits in float16.
    values = np.array([[1, -0.5], [-1, 0.5], [0.25, 0], [0, -0.75]], dtype=np.float16)
    if name == "nll_loss":
        values = F.log_softmax(to_torch(values, dtype=torch.float32), dim=1).half().numpy()
    targets = []
    torch_targets = []
    if name in ("cross_entropy", "nll_loss"):
        labels = np.array([0, 1, 1, 0], dtype=np.int64)
        targets = [lunar.Tensor(labels, dtype=np.int64)]
        torch_targets = [to_torch(labels)]
    elif name == "mean_squared_error":
        target = np.full_like(values, 0.25)
        targets = [lunar.Tensor(target, dtype=np.float16)]
        torch_targets = [to_torch(target, dtype=torch.float32)]

    x = to_torch(values, dtype=torch.float32, requires_grad=True)
    expected = reference(x, *torch_targets)
    expected.backward()

    with gpu_amp.autocast():
        p = lunar.Parameter(values)
        activation = p.to_compute()
        assert activation.dtype == np.float16
        loss = getattr(lunar.ops, name)(activation, *targets)
    gpu_amp.scale_loss(loss).backward()
    assert p.master.grad.dtype == np.float32
    assert_close_torch(p.master.grad / scale, x.grad, rtol=np.finfo(np.float16).eps, atol=0)
    assert loss.dtype == np.float32
    assert_close_torch(loss, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("as_tensor", [
    pytest.param(False, id="cupy"),
    pytest.param(True, id="tensor"),
])
def test_mse_with_float32_target_keeps_large_loss_finite(lunar, gpu, gpu_amp, as_tensor):
    from lunarlearn.nn.loss import MeanSquaredError

    predictions = lunar.Tensor([[301.0], [-302.0]], dtype=np.float16)
    target = gpu.array([[1.0], [-2.0]], dtype=gpu.float32)
    if as_tensor:
        target = lunar.Tensor(target, dtype=np.float32)
    with gpu_amp.autocast():
        loss = MeanSquaredError()(predictions, target)
    assert loss.dtype == np.float32
    assert loss.data.item() == (300**2 + (-300)**2) / 2


@pytest.mark.gpu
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
    ("neg", "float32", "float16"),
    ("var", "float16", "float32"),
    ("var", "float32", "float32"),
    ("add", "float32", "float16"),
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
def test_mask_reductions_preserve_count_and_fraction_types(lunar, gpu_amp):
    mask = lunar.Tensor([True, False, True], dtype=bool)
    with gpu_amp.autocast():
        count = mask.sum()
        fraction = mask.mean()
    assert count.dtype == np.int64
    assert count.data.item() == 2
    assert fraction.dtype == np.float32
    assert fraction.data.item() == np.float32(2 / 3)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1, 65536])
def test_embedding_gradient_sums_repeated_ids_in_master_precision(lunar, gpu, gpu_amp, scale):
    from lunarlearn.nn.layers import Embedding

    lunar.set_scaling_factor(scale)
    ids = np.array([1] * 4096 + [0, 2, 2]).reshape(-1, 1)
    # Each scaled contribution is 7, so row 1 sums to 28672, inside the float16 range.
    # Equal contributions keep the result independent of the order of the atomic additions.
    weight = 7 / scale
    layer = Embedding(vocab_size=4, emb_dim=8)
    with gpu_amp.autocast():
        out = layer(lunar.Tensor(ids, dtype=np.int64))
        assert out.dtype == np.float16
    # The loss stays in float32: a float16 multiply would receive the scale 65536 as inf.
    loss = lunar.ops.sum(out.astype(np.float32) * weight)
    gpu_amp.scale_loss(loss).backward()

    grad = layer.W.grad
    assert isinstance(grad, gpu.ndarray)
    assert grad.dtype == np.float32
    source = torch.full((ids.size, 8), weight * scale, dtype=torch.float64)
    expected = torch.zeros(4, 8, dtype=torch.float64).index_add_(0, torch.from_numpy(ids.ravel()), source)
    # One rounding of the total to float16 leaves a relative error of at most 2**-11.
    np.testing.assert_allclose(grad.get(), expected.numpy(), rtol=2**-11, atol=0)


# F4.10b: |x| = 100 gives x ** 3 = 1e6, beyond the float16 maximum of 65504.
@pytest.mark.gpu
@pytest.mark.parametrize("source", ["float16", "float32"])
@pytest.mark.parametrize("exponent", [2, 3, 2.5])
def test_power_keeps_float32_beyond_half_range(lunar, gpu, gpu_amp, exponent, source):
    values = np.array([-100.0, -40.5, 0.0, 41.0, 100.0], dtype=source)
    if exponent == 2.5:
        values = np.abs(values)
    x = lunar.Tensor(values, dtype=source, requires_grad=True)
    ref = to_torch(values.astype("float32"), requires_grad=True)
    with gpu_amp.autocast():
        out = x ** exponent
    expected = ref ** exponent
    assert out.dtype == np.float32
    assert_close_torch(out, expected)
    # A small upstream gradient keeps x.grad inside the range of a float16 input.
    out.backward(gpu.full(5, 0.125, dtype="float32"))
    expected.backward(torch.full((5,), 0.125))
    assert x.grad.dtype == np.dtype(source)
    assert_close_torch(x.grad, ref.grad, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("source", ["float16", "float32"])
def test_gelu_saturates_without_overflow(lunar, gpu, gpu_amp, source):
    from lunarlearn.nn.activations import gelu

    # From |x| = 256 even x * x overflows in float16, and a half cube would give 0 * inf = NaN in backward.
    values = np.array([-300.0, -100.0, -41.0, 0.0, 0.5, 41.0, 100.0, 300.0], dtype=source)
    x = lunar.Tensor(values, dtype=source, requires_grad=True)
    ref = to_torch(values.astype("float32"), requires_grad=True)
    with gpu_amp.autocast():
        out = gelu(x)
    expected = F.gelu(ref, approximate="tanh")
    out.backward(gpu.ones(8, dtype=out.dtype))
    expected.backward(torch.ones(8))
    assert_close_torch(out, expected, rtol=2e-3, atol=2e-3)
    assert_close_torch(x.grad, ref.grad, rtol=2e-3, atol=2e-3)
