import numpy as np
import pytest
import torch

from lunarlearn.core.backend.backend import no_grad
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def test_requires_grad_reads_master(lunar):
    p = lunar.Parameter([1.5], requires_grad=False)
    p.master.requires_grad_(True)
    assert p.requires_grad is True
    assert p.state_dict()["requires_grad"] is True


def test_frozen_copy_per_forward(lunar, ops_backend):
    p = lunar.Parameter([2., -3.])
    ref = to_torch(p.data, requires_grad=True)
    for frozen in (False, True, False):
        p.zero_grad()
        p.frozen = frozen
        ref.grad = None
        ref.requires_grad_(not frozen)
        x = lunar.Tensor([[1., 2.], [3., 4.]], requires_grad=True)
        tx = to_torch(x, requires_grad=True)
        weight = p.to_compute()
        (x * weight).sum().backward()
        (tx * ref).sum().backward()
        assert_close_torch(x.grad, tx.grad)
        assert p.requires_grad and p.master.requires_grad
        assert weight.requires_grad == ref.requires_grad
        if frozen:
            assert p.grad is ref.grad is None
        else:
            assert_close_torch(p.grad, ref.grad)


def test_restored_frozen_copy_is_independent(lunar, ops_backend):
    p = lunar.Parameter([1., 2.])
    p.frozen = True
    restored = lunar.Parameter([0., 0.])
    restored.load_state_dict(p.state_dict())
    weight = restored.to_compute()
    assert restored.frozen and restored.requires_grad
    assert not weight.requires_grad and not weight._prev
    weight.data[0] = 9
    assert restored.data[0].item() == 1


@pytest.mark.parametrize("override", [None, "float32"])
def test_frozen_copy_follows_autocast(lunar, ops_backend, monkeypatch, override):
    from lunarlearn.amp import amp

    lunar.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    monkeypatch.setattr(amp._AmpState, "available", True)
    p = lunar.Parameter([0.1, -0.3])
    p.frozen = True
    expected = to_torch(p.data).to(torch.float32 if override else torch.float16)
    with amp.autocast(dtype=override):
        weight = p.to_compute()
    assert weight.dtype == np.dtype(override or "float16")
    assert_close_torch(weight, expected, rtol=0, atol=0)
    assert p.to_compute().dtype == p.data.dtype == np.float64


def test_frozen_copy_keeps_activation_hooks(lunar):
    p = lunar.Parameter([0.1, -0.3])
    p.frozen = True
    seen = []
    p.register_activation_hook(lambda out: seen.append(out.data.copy()))
    p.to_compute() * 2
    assert len(seen) == 1
    assert_close_torch(seen[0], to_torch([0.2, -0.6]))


def test_requires_grad_controls_backward(lunar):
    p = lunar.Parameter([[0.5, -2.0]])
    weight = to_torch(p.data)
    for enabled in (False, True):
        p.requires_grad = enabled
        weight.requires_grad_(enabled)
        x = lunar.Tensor([[1.0], [3.0]], requires_grad=True)
        ref = to_torch(x, requires_grad=True)
        (x * p.to_compute()).sum().backward()
        (ref * weight).sum().backward()
        assert_close_torch(x.grad, ref.grad)
        if enabled:
            assert_close_torch(p.grad, weight.grad)
        else:
            assert p.grad is weight.grad is None
        assert p.master.requires_grad is enabled


@pytest.mark.parametrize("source", ["array", "tensor", "list"])
def test_parameter_rejects_complex_data(lunar, source):
    data = np.array([0.3 + 0.7j], dtype=np.complex64)
    if source == "tensor":
        data = lunar.Tensor(data, dtype=data.dtype)
    elif source == "list":
        data = data.tolist()
    with pytest.raises(ValueError, match="(?i)complex"):
        lunar.Parameter(data)


@pytest.mark.parametrize("entry", ["data", "grad", "load_data", "load_grad"])
def test_parameter_rejects_complex_update(lunar, entry):
    parameter = lunar.Parameter([1.0, 2.0])
    parameter.grad = np.array([3.0, 4.0])
    value = np.array([1j, 2.0])
    with pytest.raises(ValueError, match="(?i)complex"):
        if entry == "load_data":
            parameter.load_state_dict({"master_data": value})
        elif entry == "load_grad":
            parameter.load_state_dict({"master_grad": value})
        else:
            setattr(parameter, entry, value)
    np.testing.assert_array_equal(parameter.data, [1.0, 2.0])
    np.testing.assert_array_equal(parameter.grad, [3.0, 4.0])


def test_initial_compute_preserves_full_precision_without_amp(ops_backend, lunar):
    parameter = lunar.Parameter([1 + 2**-30])
    assert parameter.compute.dtype == np.float64
    assert parameter.compute.data.item() == 1 + 2**-30


@pytest.fixture
def amp(lunar, monkeypatch):
    from lunarlearn.amp import amp
    from lunarlearn.core.backend import backend

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if backend.get_device() == "cpu":
        monkeypatch.setattr(amp._AmpState, "available", property(lambda self: backend.MIXED_PRECISION))
    return amp


def test_compute_outside_autocast(lunar, amp):
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.array([1 + 2**-12], dtype=np.float32)
    parameter = lunar.Parameter(values)
    assert parameter.compute.dtype == np.float32
    assert_close_torch(parameter.compute, values, rtol=0, atol=0)
    assert parameter.to_compute().dtype == np.float32
    with amp.autocast():
        assert parameter.to_compute().dtype == np.float16
    assert parameter.to_compute().dtype == np.float32
    assert_close_torch(parameter.compute, values, rtol=0, atol=0)


@pytest.mark.parametrize("options", [{"enabled": False}, {"dtype": np.float32}])
def test_compute_respects_nested_autocast(lunar, amp, options):
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.array([1 + 2**-12], dtype=np.float32)
    with amp.autocast():
        parameter = lunar.Parameter(values)
        with amp.autocast(**options):
            compute = parameter.to_compute()
            assert compute.dtype == np.float32
            assert_close_torch(compute, values, rtol=0, atol=0)
        assert parameter.to_compute().dtype == np.float16


def test_compute_without_amp_device(lunar, amp, monkeypatch):
    lunar.set_mixed_precision(True)
    monkeypatch.setattr(amp._AmpState, "available", False)
    with amp.autocast():
        parameter = lunar.Parameter([0.1])
        assert parameter.compute.dtype == np.float64
        assert parameter.to_compute().dtype == np.float64


def test_amp_master_accumulates_half_gradients_in_float32(ops_backend, lunar, amp):
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.array([1 + 2**-12, -0.3], dtype=np.float32)
    with amp.autocast():
        parameter = lunar.Parameter(values)
    assert parameter.master.dtype == np.float32
    assert parameter.compute.dtype == np.float16
    assert_close_torch(parameter.data, values, rtol=0, atol=0)
    assert_close_torch(parameter.compute, values.astype(np.float16))

    # Each contribution fits in float16, but their sum at 1 requires float32.
    for weight in (1, 2**-12):
        with amp.autocast():
            compute = parameter.to_compute()
        assert compute.dtype == np.float16
        (compute * weight).sum().backward()

    assert parameter.grad is parameter.master.grad
    assert parameter.grad.dtype == np.float32
    assert isinstance(parameter.grad, ops_backend.xp.ndarray)
    assert_close_torch(parameter.grad, np.full(2, 1 + 2**-12), rtol=0, atol=0)


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("mixed_precision", [False, True], ids=["full-precision", "amp"])
def test_parameter_master_and_compute(lunar, amp, mixed_precision, requires_grad):
    from lunarlearn.core.backend import backend

    backend.set_mixed_precision(mixed_precision)
    values = np.array([0.1, -0.3])
    with amp.autocast():
        parameter = lunar.Parameter(values, requires_grad=requires_grad)
        compute = parameter.to_compute()
    reference = torch.nn.Parameter(to_torch(values), requires_grad=requires_grad)
    ref_compute = reference.to(torch.float16) if mixed_precision else reference

    assert parameter.requires_grad is reference.requires_grad
    assert parameter.master.requires_grad is reference.requires_grad
    assert compute.requires_grad is ref_compute.requires_grad
    assert compute is parameter.compute
    assert parameter.master.dtype == reference.detach().numpy().dtype
    assert compute.dtype == ref_compute.detach().numpy().dtype
    assert_close_torch(parameter.data, reference)
    assert_close_torch(compute, ref_compute)

    parameter.data[0] = 0.7
    with torch.no_grad():
        reference[0] = 0.7
    ref_compute = reference.to(torch.float16) if mixed_precision else reference
    with amp.autocast():
        assert_close_torch(parameter.to_compute(), ref_compute)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_parameter_master_respects_requires_grad_inside_no_grad(lunar, requires_grad):
    values = np.array([0.1, -0.3])
    with no_grad(), torch.no_grad():
        parameter = lunar.Parameter(values, requires_grad=requires_grad)
        reference = torch.nn.Parameter(to_torch(values), requires_grad=requires_grad)

    assert parameter.requires_grad is reference.requires_grad
    assert parameter.master.requires_grad is reference.requires_grad


@pytest.mark.parametrize("mixed_precision", [False, True], ids=["full-precision", "amp"])
def test_parameter_compute_backward_populates_master_grad(lunar, amp, mixed_precision):
    from lunarlearn.core.backend import backend

    backend.set_mixed_precision(mixed_precision)
    values = np.array([0.1, -0.3])
    with amp.autocast():
        parameter = lunar.Parameter(values)
        compute = parameter.to_compute()
    reference = torch.nn.Parameter(to_torch(values))
    ref_compute = reference.to(torch.float16) if mixed_precision else reference
    coefficients = np.array([0.7, -1.1], dtype=compute.dtype)
    upstream = np.array([0.3, 0.9], dtype=compute.dtype)
    actual = compute * lunar.Tensor(coefficients, dtype=coefficients.dtype)
    expected = ref_compute * to_torch(coefficients)

    assert_close_torch(actual, expected)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert parameter.grad is parameter.master.grad
    assert parameter.master.grad.dtype == reference.grad.numpy().dtype
    assert_close_torch(parameter.master.grad, reference.grad)

    parameter.zero_grad()
    assert parameter.grad is None


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("kind", ["Tensor", "Parameter"])
def test_load_state_on_destination_device(lunar, gpu, device, kind):
    from lunarlearn.core.tensor.utils import ensure_tensor

    if device == "gpu":
        lunar.use_gpu(warmup=False)
    cls = getattr(lunar, kind)
    target = cls(np.zeros(2), requires_grad=True)
    if device == "gpu":
        lunar.use_cpu()
    else:
        lunar.use_gpu(warmup=False)
    source = cls(np.array([1.0, 3.0]), requires_grad=True)
    ensure_tensor(source).backward(lunar.Tensor([2.0, 4.0]))
    target.load_state_dict(source.state_dict())
    module = gpu if device == "gpu" else np
    assert isinstance(target.data, module.ndarray)
    assert isinstance(target.grad, module.ndarray)
    assert_close_torch(target.data, torch.tensor([1.0, 3.0], dtype=torch.float64))
    assert_close_torch(target.grad, torch.tensor([2.0, 4.0], dtype=torch.float64))
    if kind == "Parameter":
        assert target.to_compute().device == device


def test_parameter_master_accumulates_gradients_from_fresh_compute_copies(lunar):
    values = np.array([0.1, -0.3])
    parameter = lunar.Parameter(values)
    reference = torch.nn.Parameter(to_torch(values))

    for weight in (0.3, 0.7):
        (parameter.to_compute() * weight).sum().backward()
        (reference * weight).sum().backward()

    assert_close_torch(parameter.grad, reference.grad)


def test_parameter_activation_hook_runs_once_on_compute_copy(lunar):
    parameter = lunar.Parameter(np.array([0.1, -0.3]))
    compute = parameter.to_compute()
    seen = []

    def record(output):
        seen.append(output.data.copy())

    parameter.register_activation_hook(record)
    compute * 0.7

    assert len(seen) == 1
    assert_close_torch(seen[0], to_torch([0.1, -0.3]) * 0.7)


@pytest.mark.parametrize(
    "with_grad", [True, False]
)
def test_parameter_state_roundtrip_over_existing_parameter(lunar, with_grad):
    values = np.array([0.1, -0.3])
    source = lunar.Parameter(values, requires_grad=with_grad)
    target = lunar.Parameter(np.array([1.1, 1.3]), requires_grad=with_grad)
    source.weight_decay = 0.1
    source.lr_scale = 0.7
    reference = torch.nn.Parameter(to_torch(values), requires_grad=with_grad)
    target.master.grad = np.array([1.1, 1.1])
    if with_grad:
        (source.to_compute() * 0.3).sum().backward()
        (reference * 0.3).sum().backward()
    # Freezing does not discard an existing gradient from an earlier forward.
    source.frozen = True

    target.load_state_dict(source.state_dict())

    assert_close_torch(target.data, reference)
    assert_close_torch(target.to_compute(), reference)
    assert target.requires_grad is with_grad
    assert target.weight_decay == 0.1
    assert target.lr_scale == 0.7
    assert target.frozen is True
    if with_grad:
        assert_close_torch(target.grad, reference.grad)
    else:
        assert target.grad is None


@pytest.mark.parametrize("requires_grad", [True, False])
def test_loading_parameter_state_updates_master_and_future_compute(lunar, requires_grad):
    values = np.array([0.1, -0.3])
    source = lunar.Parameter(values, requires_grad=requires_grad)
    target = lunar.Parameter(values, requires_grad=not requires_grad)
    reference = to_torch(values, requires_grad=requires_grad)

    target.load_state_dict(source.state_dict())
    compute = target.to_compute()
    assert target.requires_grad is reference.requires_grad
    assert target.master.requires_grad is reference.requires_grad
    assert compute.requires_grad is reference.requires_grad

    if requires_grad:
        (compute * compute).sum().backward()
        (reference * reference).sum().backward()
        assert_close_torch(target.grad, reference.grad)


@pytest.mark.parametrize("field", ["master_data", "master_grad"])
@pytest.mark.parametrize("saved", [(1,), (2, 3)])
def test_parameter_load_shape_mismatch(lunar, field, saved):
    target = lunar.Parameter(np.arange(3.), requires_grad=True)
    target.grad = np.full(3, 2.)
    state = {"master_data": np.full(3, 7.), field: np.ones(saved)}
    with pytest.raises(ValueError) as error:
        target.load_state_dict(state)
    message = str(error.value)
    assert field in message and str(saved) in message and "(3,)" in message
    np.testing.assert_array_equal(target.data, np.arange(3.))
    np.testing.assert_array_equal(target.grad, np.full(3, 2.))
