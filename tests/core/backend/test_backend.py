import doctest

import numpy as np
import pytest

from tests.helpers import assert_close_torch


def test_default_tensor_uses_float64():
    from lunarlearn.core import Tensor

    assert Tensor([1.0]).dtype == np.float64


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


@pytest.mark.xfail(strict=True, reason="K-012", raises=AttributeError)
def test_checkpoint_reenables_grad_for_recomputation(lunar, monkeypatch):
    from lunarlearn.core.backend.backend import no_grad
    from lunarlearn.core.tensor.utils import checkpoint

    # Isolate checkpoint from the known K-003 blocker in Tensor's graph traversal.
    monkeypatch.setattr(lunar.Tensor, "__hash__", object.__hash__)
    grad_modes = []

    def identity(value):
        grad_modes.append(lunar.is_grad_enabled())
        return value

    tensor = lunar.Tensor([2.0, -3.0], requires_grad=True)
    output = checkpoint(identity, tensor)
    np.testing.assert_array_equal(output.data, [2.0, -3.0])

    with no_grad():
        output.backward(np.array([3.0, 4.0]))
        assert not lunar.is_grad_enabled()

    assert grad_modes == [False, True]
    np.testing.assert_array_equal(tensor.grad, [3.0, 4.0])


@pytest.mark.xfail(strict=True, reason="K-054", raises=AssertionError)
def test_use_cpu_preserves_numpy_rng(lunar, capsys):
    np.random.random(5)
    state = np.random.get_state()

    lunar.use_cpu()

    np.testing.assert_equal(np.random.get_state(), state)
    assert capsys.readouterr().out == ""


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-054", raises=AssertionError)
def test_use_gpu_preserves_numpy_and_cupy_rng(lunar, gpu, capsys):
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


@pytest.mark.xfail(strict=True, reason="K-032", raises=doctest.UnexpectedException)
def test_backend_docstring_example(lunar):
    from lunarlearn.core.backend import backend

    example = doctest.DocTestFinder().find(backend)[0]
    assert example.examples
    doctest.DebugRunner().run(example)
