"""Operation devices after changing the backend in the current process."""

import numpy as np
import pytest

from tests.helpers import assert_close_torch, to_torch

pytestmark = pytest.mark.gpu


def test_operations_after_switch_to_gpu(lunar, gpu):
    ops = lunar.ops
    lunar.use_gpu(warmup=False)
    data = np.array([[1.0, -2.0], [3.0, 4.0]])
    x = lunar.Tensor(data)
    ref = to_torch(data)
    for result, expected in (
        (ops.add(x, x), ref + ref),
        (ops.sum(x), ref.sum()),
        (ops.matmul(x, x), ref @ ref),
        (ops.sigmoid(x), ref.sigmoid()),
    ):
        assert isinstance(result.data, gpu.ndarray)
        assert_close_torch(result, expected)


def test_factories_read_current_dtype_and_device(lunar, gpu):
    ops = lunar.ops
    x = lunar.Tensor([1.0, 2.0])
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    for result in (
        ops.zeros((2,)), ops.ones((2,)), ops.full((2,), 7), ops.arange(2),
        ops.eye(2), ops.random_normal((2,)), ops.random_uniform((2,)),
    ):
        assert isinstance(result.data, gpu.ndarray)
        assert result.dtype == np.float32
    for result in (ops.zeros_like(x), ops.ones_like(x), ops.full_like(x, 7)):
        assert isinstance(result.data, np.ndarray)
        assert result.dtype == np.float32
    assert ops.random_uniform((2,), dtype="float64").dtype == np.float64


@pytest.mark.parametrize("operation", ["add", "concatenate", "where", "mean_squared_error"])
def test_mixed_tensor_devices_raise(lunar, operation):
    cpu = lunar.Tensor([1.0, 2.0])
    gpu = lunar.Tensor([3.0, 4.0], device="gpu")
    args = {
        "add": (cpu, gpu),
        "concatenate": ([gpu, cpu],),
        "where": (cpu, gpu, gpu),
        "mean_squared_error": (gpu, cpu),
    }
    with pytest.raises(RuntimeError) as error:
        getattr(lunar.ops, operation)(*args[operation])
    assert str(error.value) == (
        "Expected all tensors on the same device, got cpu and gpu. "
        "Move them with Tensor.to(device)."
    )


@pytest.mark.parametrize(
    "operation",
    ["+", "reverse +", "divide", "eq", "matmul", "dot", "solve", "concatenate", "stack",
     "einsum", "where", "scatter", "mean_squared_error", "clip"],
)
def test_raw_cupy_operand_cannot_move_implicitly_to_cpu(lunar, gpu, operation):
    ops = lunar.ops
    x = lunar.Tensor(np.eye(2))
    raw = gpu.ones((2, 2))
    calls = {
        "+": lambda: x + raw,
        "reverse +": lambda: raw + x,
        "dot": lambda: ops.dot(x[0], raw[0]),
        "concatenate": lambda: ops.concatenate([x, raw]),
        "stack": lambda: ops.stack([x, raw]),
        "einsum": lambda: ops.einsum("ij,jk->ik", x, raw),
        "where": lambda: ops.where(x > 0, x, raw),
        "scatter": lambda: ops.scatter(x, 0, np.array([[0, 1], [1, 0]]), raw),
        "clip": lambda: ops.clip(x, 0, raw),
    }
    with pytest.raises(RuntimeError) as error:
        if operation in calls:
            calls[operation]()
        else:
            getattr(ops, operation)(x, raw)
    assert str(error.value) == (
        "Expected all tensors on the same device, got cpu and gpu. "
        "Move them with Tensor.to(device)."
    )


def test_host_inputs_follow_gpu_tensor_on_cpu_backend(lunar, gpu):
    ops = lunar.ops
    values = np.array([3.0, 1.0, -4.0])
    x = lunar.Tensor(values, requires_grad=True, device="gpu")
    mask = np.array([True, False, True])
    index = np.array([2, 0, 2])
    assert lunar.get_device() == "cpu"
    for result, expected in (
        (ops.add(values, x), values * 2),
        (ops.where(mask, x, 0), np.where(mask, values, 0)),
        (ops.concatenate([values, x]), np.concatenate([values, values])),
        (ops.gather(x, 0, index), values[index]),
        (x[mask], values[mask]),
    ):
        assert isinstance(result.data, gpu.ndarray)
        np.testing.assert_array_equal(result.numpy(), expected)
    x[index].sum().backward()
    assert isinstance(x.grad, gpu.ndarray)
    np.testing.assert_array_equal(x.grad.get(), np.bincount(index))


@pytest.mark.parametrize("operation", ["dropout", "multinomial"])
def test_random_operation_applies_pending_seed_only_on_gpu_data(lunar, gpu, operation):
    from lunarlearn.core.backend import backend

    cpu = lunar.Tensor(np.ones((2, 16)))
    cuda = lunar.Tensor(cpu, device="gpu")
    draw = getattr(lunar.ops, operation)
    rng = gpu.random.RandomState(42)
    if operation == "dropout":
        options = {"keep_prob": 0.5}
        expected = 2.0 * (rng.random_sample(cpu.shape) < 0.5)
    else:
        options = {"num_samples": 8}
        weights = gpu.full(16, 1.0 / 16)
        expected = gpu.stack([rng.choice(16, size=8, replace=True, p=weights) for _ in range(2)])

    for _ in range(2):
        lunar.set_seed(42)
        assert draw(cpu, **options).device == "cpu"
        assert backend._CUPY_SEED_PENDING
        actual = draw(cuda, **options)
        assert isinstance(actual.data, gpu.ndarray)
        np.testing.assert_array_equal(actual.numpy(), expected.get())
        assert not backend._CUPY_SEED_PENDING
        assert lunar.get_device() == "cpu"
