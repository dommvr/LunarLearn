import doctest

import numpy as np
import pytest

from tests.helpers import assert_close_torch, to_torch


def test_default_tensor_uses_config_dtype():
    from lunarlearn.core import Tensor

    assert Tensor([1.0]).dtype == np.float32


def test_lunar_fixture_uses_cpu_and_float64(lunar):
    import torch

    assert lunar.get_device() == "cpu"
    assert lunar.is_grad_enabled()
    tensor = lunar.Tensor([1.0, -2.0], requires_grad=True)
    assert tensor.dtype == np.float64
    assert isinstance(tensor.data, np.ndarray)
    assert tensor.requires_grad
    assert_close_torch(tensor, torch.tensor([1.0, -2.0], dtype=torch.float64))


def test_lunar_fixture_resets_numpy_rng(request):
    np.random.random(5)

    request.getfixturevalue("lunar")

    np.testing.assert_array_equal(
        np.random.random(4), np.random.RandomState(997).random_sample(4)
    )


def test_set_seed_is_repeatable(lunar):
    lunar.set_seed(123)
    first = np.random.random(4)
    lunar.set_seed(123)

    np.testing.assert_array_equal(np.random.random(4), first)
    np.testing.assert_array_equal(first, np.random.RandomState(123).random_sample(4))


@pytest.mark.parametrize(("name", "expected"), [("float32", np.float32), ("float64", np.float64)])
def test_set_dtype_updates_backend_defaults(lunar, name, expected):
    from lunarlearn.core.backend import backend

    lunar.set_dtype(name)

    assert backend.DTYPE == expected
    assert backend.GLOBAL_DTYPE == expected


@pytest.mark.parametrize("unsupported", ["float16", "int32", "unknown"])
def test_set_dtype_rejects_unsupported_values(lunar, unsupported):
    from lunarlearn.core.backend import backend

    with pytest.raises(ValueError, match=r"float32.*float64"):
        lunar.set_dtype(unsupported)

    assert backend.DTYPE == np.float64
    assert backend.GLOBAL_DTYPE == np.float64


def test_grad_guards_nest(lunar):
    from lunarlearn.core.backend.backend import enabled_grad, no_grad

    with no_grad():
        assert not lunar.Tensor([1.0], requires_grad=True).requires_grad
        with enabled_grad():
            assert lunar.Tensor([1.0], requires_grad=True).requires_grad
            with no_grad():
                assert not lunar.is_grad_enabled()
            assert lunar.is_grad_enabled()
        assert not lunar.is_grad_enabled()
    assert lunar.is_grad_enabled()


def test_grad_guards_restore_state_after_exceptions(lunar):
    from lunarlearn.core.backend.backend import enabled_grad, no_grad

    with pytest.raises(RuntimeError, match="outer"), no_grad():
        with pytest.raises(RuntimeError, match="inner"), enabled_grad():
            raise RuntimeError("inner")
        assert not lunar.is_grad_enabled()
        raise RuntimeError("outer")

    assert lunar.is_grad_enabled()


def test_checkpoint_reenables_grad_for_recomputation(lunar):
    from lunarlearn.core.backend.backend import no_grad
    from lunarlearn.core.tensor.utils import checkpoint

    grad_modes = []

    def cube(value):
        grad_modes.append(lunar.is_grad_enabled())
        return value * value * value

    values = np.array([2.0, -3.0])
    upstream = np.array([3.0, 4.0])
    tensor = lunar.Tensor(values, requires_grad=True)
    reference = to_torch(values, requires_grad=True)
    expected = reference * reference * reference

    output = checkpoint(cube, tensor)
    assert_close_torch(output, expected)

    with no_grad():
        output.backward(upstream)
        assert not lunar.is_grad_enabled()

    assert grad_modes == [False, True]
    expected.backward(to_torch(upstream))
    assert_close_torch(tensor.grad, reference.grad)


def test_use_cpu_preserves_numpy_rng(lunar, capsys):
    np.random.random(5)
    state = np.random.get_state()

    lunar.use_cpu()

    np.testing.assert_equal(np.random.get_state(), state)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("name", "expected"), [("CPU", "cpu"), ("Gpu", "gpu"), ("cuda", "gpu")])
def test_normalize_device(name, expected):
    from lunarlearn.core.backend import backend

    assert backend.normalize_device(name) == expected


@pytest.mark.parametrize("device", ["tpu", "", None, 1])
def test_invalid_device(device):
    from lunarlearn.core.backend import backend

    with pytest.raises(ValueError, match="cpu.*gpu.*cuda"):
        backend.to_device(np.zeros(1), device)


def test_host_arrays_and_scalars(lunar):
    from lunarlearn.core.backend import backend

    array = np.array(3)
    assert backend.is_array(array)
    assert backend.device_of(array) == "cpu"
    assert backend.to_device(array, "CPU") is array
    assert backend.get_array_module(array, 3) is np
    assert backend.get_array_module() is np
    for value in (1, np.float32(0.5), [1, 2]):
        assert not backend.is_array(value)
        assert backend.device_of(value) == "cpu"


@pytest.mark.gpu
def test_array_devices_are_independent_of_backend(lunar, gpu):
    from lunarlearn.core.backend import backend

    host = np.arange(6, dtype=np.int32).reshape(2, 3)
    device = backend.to_device(host, "CUDA")
    assert lunar.get_device() == "cpu"
    assert isinstance(device, gpu.ndarray)
    assert backend.is_array(device)
    assert backend.device_of(device) == "gpu"
    assert backend.to_device(device, "gpu") is device
    assert backend.get_array_module(1, device, np.float64(3)) is gpu
    message = "Expected all tensors on the same device, got cpu and gpu. Move them with Tensor.to(device)."
    for arrays in ((host, device), (device, host)):
        with pytest.raises(RuntimeError) as error:
            backend.get_array_module(*arrays)
        assert str(error.value) == message

    lunar.use_gpu(warmup=False)
    assert backend.get_array_module(np.float32(2), 3) is gpu
    assert backend.get_array_module(host, np.array(1)) is np
    restored = backend.to_device(device, "cpu")
    assert lunar.get_device() == "gpu"
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == device.dtype == host.dtype
    np.testing.assert_array_equal(restored, host)


@pytest.mark.gpu
@pytest.mark.parametrize("start", ["cpu", "gpu"])
def test_failed_warmup_restores_device_without_reseeding(lunar, gpu, monkeypatch, start):
    from lunarlearn.core.backend import backend

    def fail_warmup():
        assert backend.xp is gpu and lunar.get_device() == "gpu"
        raise MemoryError("warmup")

    lunar.set_seed(42)
    if start == "gpu":
        lunar.use_gpu(warmup=False)
    previous = backend.xp
    monkeypatch.setattr(backend, "warmup_cupy", fail_warmup)
    with pytest.raises(MemoryError, match="warmup"):
        lunar.use_gpu()
    assert backend.xp is previous and lunar.get_device() == start
    assert not backend._CUPY_SEED_PENDING
    expected = gpu.random.RandomState(42)
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())


@pytest.mark.gpu
def test_use_gpu_preserves_numpy_and_cupy_rng(lunar, gpu, capsys):
    lunar.use_gpu(warmup=False)
    lunar.use_cpu()
    np.random.random(5)
    expected_numpy_state = np.random.get_state()
    expected_cupy_rng = gpu.random.RandomState(997)
    gpu.random.random_sample(5)
    expected_cupy_rng.random_sample(5)

    lunar.use_gpu()

    assert lunar.get_device() == "gpu"
    np.testing.assert_equal(np.random.get_state(), expected_numpy_state)
    np.testing.assert_array_equal(
        gpu.random.random_sample(4).get(), expected_cupy_rng.random_sample(4).get()
    )
    lunar.use_cpu()
    assert lunar.get_device() == "cpu"
    np.testing.assert_equal(np.random.get_state(), expected_numpy_state)
    assert capsys.readouterr().out == ""


@pytest.mark.gpu
@pytest.mark.parametrize("first_use", ["switch", "transfer"])
def test_cpu_seed_applies_once_on_first_gpu_use(lunar, gpu, first_use):
    from lunarlearn.core.backend import backend

    lunar.set_seed(42)
    lunar.set_seed(17)
    expected = gpu.random.RandomState(17)
    if first_use == "switch":
        lunar.use_gpu(warmup=False)
    else:
        backend.to_device(np.ones(1), "gpu")
        assert lunar.get_device() == "cpu"
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())

    backend.to_device(np.ones(1), "gpu")
    lunar.use_gpu(warmup=False)
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())


def test_cpu_rng_restore_defers_cupy(lunar, monkeypatch, tmp_path):
    import lunarlearn
    from lunarlearn.core.backend import backend

    lunar.set_seed(123)
    np.random.normal(size=3)
    path = tmp_path / "rng.npz"
    lunarlearn.save({"rng": backend._rng_state()}, path)
    lunar.set_seed(5)
    state = lunarlearn.load(path)["rng"]

    def unexpected_cuda():
        pytest.fail("Restoring a pending seed on CPU must not access CUDA")

    monkeypatch.setattr(backend, "gpu_available", unexpected_cuda)
    monkeypatch.setattr(backend, "_apply_pending_seed", unexpected_cuda)
    backend._set_rng_state(state)
    assert backend._CUPY_SEED_PENDING is True
    np.testing.assert_equal(backend._rng_state(), state)


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-605")
def test_cpu_rng_restore_on_gpu(lunar, gpu):
    from lunarlearn.core.backend import backend
    from lunarlearn.data.dataloader.dataloader import DataLoader

    backend.use_cpu()
    backend.set_dtype("float32")
    backend.set_seed(123)
    state = backend._rng_state()
    assert state["cupy_seed_pending"] is True
    assert state["cupy_seed"] is None

    backend.use_gpu(warmup=False)
    loader = DataLoader(range(12), batch_size=3, shuffle=True)
    gpu.random.seed(123)
    expected_indices = gpu.random.permutation(12).get()
    expected_noise = gpu.random.normal(size=8, dtype=np.float32).get()
    for seed in (5, 6):
        backend.set_seed(seed)
        gpu.random.random_sample(4)
        backend._set_rng_state(state)
        pending = backend._CUPY_SEED_PENDING
        indices = loader._get_indices()
        noise = backend.xp.random.normal(size=8, dtype=np.float32).get()
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(noise, expected_noise)
        assert pending is False


@pytest.mark.gpu
def test_set_seed_on_gpu_resets_both_generators_immediately(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_seed(37)
    expected = gpu.random.RandomState(37)
    np.testing.assert_array_equal(np.random.random(4), np.random.RandomState(37).random_sample(4))
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())
    lunar.use_cpu()
    lunar.use_gpu(warmup=False)
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())


def test_backend_docstring_example(lunar):
    from lunarlearn.core.backend import backend

    example = doctest.DocTestFinder().find(backend)[0]
    assert example.examples
    doctest.DebugRunner().run(example)
