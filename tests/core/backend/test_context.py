"""Device and precision scopes must restore the exact settings at each entry."""

import numpy as np
import pytest


def _state():
    from lunarlearn.core.backend import backend

    return (
        backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
        backend.GLOBAL_DTYPE, backend.MIXED_PRECISION,
    )


@pytest.mark.parametrize(("name", "args", "device", "dtype", "enabled"), [
    ("mixed_precision", (), "cpu", np.float64, True),
    ("precision_scope", (), "cpu", np.float32, False),
    ("precision_and_device", ("CPU", np.float32), "cpu", np.float32, False),
    pytest.param("gpu_scope", (), "gpu", np.float64, False, marks=pytest.mark.gpu),
    pytest.param("precision_and_device", ("cuda", "float32"), "gpu", np.float32, False, marks=pytest.mark.gpu),
])
def test_scope_can_nest_and_be_reused_after_exceptions(lunar, capsys, name, args, device, dtype, enabled):
    from lunarlearn.core.backend import backend

    if device == "gpu":
        import cupy as module
    else:
        module = np
    expected = {
        "gpu_scope": module,
        "mixed_precision": enabled,
        "precision_scope": dtype,
        "precision_and_device": (module, dtype),
    }
    assert name in lunar.__all__
    scope = getattr(lunar, name)(*args)
    before = _state()
    numpy_state = np.random.get_state()
    with scope as value:
        assert value == expected[name]
        assert _state() == (module, device, dtype, np.float16, dtype, enabled)
        lunar.set_mixed_precision(not enabled)
        lunar.set_dtype("float64" if dtype is np.float32 else "float32")
        outer = _state()
        with scope:
            backend.C_DTYPE = np.float32
            lunar.use_cpu()
        assert _state() == outer
    assert _state() == before

    with pytest.raises(RuntimeError, match="inside"), scope:
        lunar.set_dtype("float32")
        lunar.set_mixed_precision(True)
        backend.C_DTYPE = np.float64
        raise RuntimeError("inside")
    assert _state() == before
    with scope as value:
        assert value == expected[name]
    assert _state() == before
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert capsys.readouterr().out == ""


@pytest.mark.gpu
@pytest.mark.parametrize(("name", "args"), [
    ("gpu_scope", ()),
    ("mixed_precision", (True,)),
    ("precision_scope", (np.dtype("float32"),)),
    ("precision_and_device", ("gpu", np.float32)),
])
def test_scopes_preserve_running_generators_without_warmup(lunar, gpu, monkeypatch, capsys, name, args):
    from lunarlearn.core.backend import backend

    lunar.use_gpu(warmup=False)
    lunar.use_cpu()
    monkeypatch.setattr(backend, "warmup_cupy", lambda: pytest.fail("unexpected GPU warmup"))
    expected = gpu.random.RandomState(997)
    gpu.random.random_sample(5)
    expected.random_sample(5)
    np.random.random(5)
    numpy_state = np.random.get_state()
    with getattr(lunar, name)(*args):
        np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("name", "args", "message"), [
    ("precision_scope", ("float16",), "float16"),
    ("precision_scope", (np.float16,), "float16"),
    ("precision_and_device", ("cpu", "float16"), "float16"),
    ("precision_and_device", ("tpu", "float32"), "tpu"),
])
def test_invalid_scope_restores_state_on_entry(lunar, name, args, message):
    before = _state()
    with pytest.raises(ValueError, match=message), getattr(lunar, name)(*args):
        pytest.fail("entered an invalid scope")
    assert _state() == before


def test_gpu_scope_requires_a_device(lunar, monkeypatch):
    from lunarlearn.core.backend import backend

    before = _state()
    monkeypatch.setattr(backend, "gpu_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"), lunar.gpu_scope():
        pytest.fail("entered a GPU scope without a GPU")
    assert _state() == before


@pytest.mark.gpu
def test_return_to_gpu_applies_seed_set_in_cpu_scope(lunar, gpu):
    lunar.use_gpu(warmup=False)
    with lunar.precision_and_device("cpu"):
        lunar.set_seed(42)
    assert lunar.get_device() == "gpu"
    expected = gpu.random.RandomState(42)
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), expected.random_sample(4).get())


@pytest.mark.gpu
def test_combined_scope_resolves_defaults_at_entry_and_restores_gpu(lunar, gpu):
    from lunarlearn.core.backend import backend

    scope = lunar.precision_and_device()
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    before = _state()
    with scope as value:
        assert value == (gpu, np.float32)
        with lunar.precision_and_device("cpu", "float64") as inner:
            assert inner == (np, np.float64)
            assert backend.get_device() == "cpu"
        assert _state() == before
    assert _state() == before
