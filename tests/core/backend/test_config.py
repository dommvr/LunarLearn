import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from tests.conftest import _BACKEND_STATE
from tests.test_imports import _PACKAGES

_ROOT = Path(__file__).resolve().parents[3]
_BLOCK_CUPY = 'import sys\nsys.modules["cupy"] = None\n'


def _run(code, cwd, config=None, args=(), *, block_cupy=True):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_ROOT)
    if config is None:
        env.pop("LUNAR_CONFIG", None)
    else:
        env["LUNAR_CONFIG"] = str(config)
    script = (_BLOCK_CUPY if block_cupy else "") + dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
        check=False,
    )


def _assert_success(result):
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize(("env_seed", "expected"), [(37, 37), (None, 42)])
def test_config_prefers_env_then_working_directory(tmp_path, env_seed, expected):
    (tmp_path / "lunar_config.yaml").write_text("seed: 42\n", encoding="utf-8")
    config = None
    if env_seed is not None:
        config = "explicit.yaml"
        (tmp_path / config).write_text(f"seed: {env_seed}\n", encoding="utf-8")

    result = _run(
        f"""
        from lunarlearn.core.backend.config import CONFIG
        from lunarlearn.core.backend import backend

        assert CONFIG["seed"] == {expected}
        assert backend.SEED == {expected}
        """,
        tmp_path,
        config,
    )
    _assert_success(result)


def test_missing_env_config_falls_back_to_working_directory(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("seed: 42\n", encoding="utf-8")
    result = _run(
        """
        from lunarlearn.core.backend import backend

        assert backend.SEED == 42
        """,
        tmp_path,
        "missing.yaml",
    )
    _assert_success(result)


def test_config_falls_back_to_packaged_file(tmp_path):
    result = _run(
        """
        from lunarlearn.core.backend.config import CONFIG

        assert CONFIG["device"] == "cpu"
        assert CONFIG["dtype"] == "float32"
        assert CONFIG["seed"] == 997
        """,
        tmp_path,
    )
    _assert_success(result)


def test_autograd_key_controls_gradient_recording(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("autograd: false\n", encoding="utf-8")

    result = _run(
        """
        from lunarlearn.core import Tensor, is_grad_enabled

        assert is_grad_enabled() is False
        assert Tensor([1.0], requires_grad=True).requires_grad is False
        """,
        tmp_path,
    )
    _assert_success(result)


def test_import_ignores_sys_argv(tmp_path):
    result = _run(
        """
        from lunarlearn.core import Tensor

        assert Tensor([1.0]).dtype.name == "float32"
        """,
        tmp_path,
        args=("--unknown-app-option", "--device", "printer", "--help"),
    )
    _assert_success(result)


def test_cli_overrides_are_available_on_request(tmp_path):
    (tmp_path / "chosen.yaml").write_text("seed: 7\nautograd: false\n", encoding="utf-8")
    result = _run(
        """
        from lunarlearn.core.backend.config import load_config, parse_cli_args

        assert parse_cli_args() == {"config": "chosen.yaml", "seed": 17, "mixed_precision": True}
        config = load_config()
        assert (config["seed"], config["mixed_precision"], config["autograd"]) == (17, True, False)
        """,
        tmp_path,
        args=("--config", "chosen.yaml", "--seed", "17", "--mixed_precision", "true"),
    )
    _assert_success(result)


@pytest.mark.parametrize("filename", ["true", "false"])
def test_boolean_looking_config_path_is_a_filename(tmp_path, monkeypatch, filename):
    from lunarlearn.core.backend.config import load_config

    monkeypatch.chdir(tmp_path)
    (tmp_path / filename).write_text("seed: 23\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["app", "--config", filename, "--autograd", "false"])
    assert load_config() == {"config": filename, "seed": 23, "autograd": False}


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_apply_cli_settings(lunar, monkeypatch, device):
    from lunarlearn.core import apply_config
    from lunarlearn.core.backend import backend
    from lunarlearn.core.backend.config import load_config

    monkeypatch.setattr(sys, "argv", [
        "app", "--device", device, "--dtype", "float32", "--seed", "17",
        "--mixed_precision", "true", "--autograd", "false", "--scaling_factor", "128",
    ])
    settings = load_config()
    assert lunar.get_device() == "cpu" and backend.DTYPE == np.float64 and backend.SEED == 997
    apply_config(settings)

    tensor = lunar.Tensor([[0, 0, 0], [0, 0, 0]])
    assert tensor.device == device
    array = tensor.data
    assert backend.device_of(array) == lunar.get_device() == device
    assert array.dtype == backend.GLOBAL_DTYPE == np.float32
    assert backend.MIXED_PRECISION is True and not lunar.is_grad_enabled()
    assert backend.SCALING_FACTOR == 128
    assert backend.SEED == 17
    np.testing.assert_array_equal(np.random.random(4), np.random.RandomState(17).random_sample(4))
    if device == "gpu":
        import cupy

        assert isinstance(array, cupy.ndarray)
        expected = cupy.random.RandomState(17)
        np.testing.assert_array_equal(cupy.random.random_sample(4).get(), expected.random_sample(4).get())
    else:
        assert isinstance(array, np.ndarray)


def test_partial_config_leaves_omitted_settings_and_rng_untouched(lunar):
    from lunarlearn.core.backend import backend

    lunar.set_seed(73)
    np.random.random(2)
    state = np.random.get_state()
    before = {name: getattr(backend, name) for name in _BACKEND_STATE}
    lunar.apply_config({"mixed_precision": True})
    assert {name: getattr(backend, name) for name in _BACKEND_STATE} == {
        **before, "MIXED_PRECISION": True,
    }
    np.testing.assert_equal(np.random.get_state(), state)


@pytest.mark.parametrize("invalid", [
    {"seed": -1}, {"device": "tpu"}, {"dtype": "float16"}, {"autograd": "false"},
    {"mixed_precision": 1}, {"scaling_factor": "invalid"},
])
def test_apply_config_rejects_invalid_values_without_side_effects(lunar, invalid):
    from lunarlearn.core.backend import backend

    before = {name: getattr(backend, name) for name in _BACKEND_STATE}
    state = np.random.get_state()
    with pytest.raises(ValueError):
        lunar.apply_config({"dtype": "float32", "seed": 17, "autograd": False, **invalid})
    assert {name: getattr(backend, name) for name in _BACKEND_STATE} == before
    np.testing.assert_equal(np.random.get_state(), state)


@pytest.mark.gpu
@pytest.mark.parametrize("failure", ["scaling_factor", "cupy_seed"])
def test_failed_config_preserves_both_rng_sequences(lunar, gpu, monkeypatch, failure):
    from lunarlearn.core.backend import backend

    def fail_seed(seed):
        raise MemoryError("CuPy seed")

    lunar.use_gpu(warmup=False)
    lunar.set_seed(73)
    cpu_rng = np.random.RandomState(73)
    gpu_rng = gpu.random.RandomState(73)
    np.random.random(3)
    cpu_rng.random_sample(3)
    gpu.random.random_sample(3)
    gpu_rng.random_sample(3)
    before = {name: getattr(backend, name) for name in _BACKEND_STATE}
    if failure == "scaling_factor":
        with pytest.raises(ValueError):
            lunar.apply_config({"seed": 17, "scaling_factor": "invalid"})
    else:
        monkeypatch.setattr(gpu.random, "seed", fail_seed)
        with pytest.raises(MemoryError, match="CuPy seed"):
            lunar.apply_config({"seed": 17})
    assert {name: getattr(backend, name) for name in _BACKEND_STATE} == before
    np.testing.assert_array_equal(np.random.random(4), cpu_rng.random_sample(4))
    np.testing.assert_array_equal(gpu.random.random_sample(4).get(), gpu_rng.random_sample(4).get())


def test_interrupted_config_restores_state(lunar, monkeypatch):
    from lunarlearn.core.backend import backend

    set_seed = backend.set_seed

    def interrupt(seed):
        set_seed(seed)
        raise KeyboardInterrupt

    monkeypatch.setattr(backend, "set_seed", interrupt)
    before = {name: getattr(backend, name) for name in _BACKEND_STATE}
    state = np.random.get_state()
    with pytest.raises(KeyboardInterrupt):
        lunar.apply_config({"dtype": "float32", "seed": 17})
    assert {name: getattr(backend, name) for name in _BACKEND_STATE} == before
    np.testing.assert_equal(np.random.get_state(), state)


def test_apply_config_rolls_back_if_gpu_is_unavailable(lunar, monkeypatch):
    from lunarlearn.core.backend import backend

    monkeypatch.setattr(backend, "gpu_available", lambda: False)
    before = {name: getattr(backend, name) for name in _BACKEND_STATE}
    state = np.random.get_state()
    with pytest.raises((ImportError, RuntimeError), match="CuPy|CUDA"):
        lunar.apply_config({
            "device": "gpu", "dtype": "float32", "seed": 17, "mixed_precision": True,
            "autograd": False, "scaling_factor": 8,
        })
    assert {name: getattr(backend, name) for name in _BACKEND_STATE} == before
    np.testing.assert_equal(np.random.get_state(), state)


def test_cli_rejects_float16_as_default_dtype(tmp_path):
    result = _run(
        """
        from lunarlearn.core.backend.config import parse_cli_args

        try:
            parse_cli_args()
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("CLI accepted float16 as the default dtype")
        """,
        tmp_path,
        args=("--dtype", "float16"),
    )
    _assert_success(result)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_config_sets_supported_dtype(tmp_path, dtype):
    (tmp_path / "lunar_config.yaml").write_text(f"dtype: {dtype}\n", encoding="utf-8")
    result = _run(
        f"""
        from lunarlearn.core import Tensor
        from lunarlearn.core.backend import backend
        import numpy as np

        assert backend.DTYPE == backend.GLOBAL_DTYPE == np.dtype({dtype!r}).type
        assert Tensor([1.0]).dtype.name == {dtype!r}
        """,
        tmp_path,
    )
    _assert_success(result)


@pytest.mark.parametrize("dtype", ["float16", "int32", "unknown"])
def test_config_rejects_unsupported_dtype(tmp_path, dtype):
    (tmp_path / "lunar_config.yaml").write_text(f"dtype: {dtype}\n", encoding="utf-8")
    result = _run(
        """
        try:
            import lunarlearn.core
        except ValueError as exc:
            assert "float32" in str(exc) and "float64" in str(exc)
        else:
            raise AssertionError("import accepted an unsupported default dtype")
        """,
        tmp_path,
    )
    _assert_success(result)


@pytest.mark.parametrize("config", [None, "minimal.yaml"])
def test_mixed_precision_is_disabled_by_default(tmp_path, config):
    (tmp_path / "minimal.yaml").write_text("device: cpu\n", encoding="utf-8")
    result = _run(
        """
        from lunarlearn.core.backend import backend

        assert backend.MIXED_PRECISION is False
        """,
        tmp_path,
        config,
    )
    _assert_success(result)


def test_mixed_precision_can_be_enabled_in_config(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("mixed_precision: true\n", encoding="utf-8")
    result = _run(
        """
        from lunarlearn.core.backend import backend

        assert backend.MIXED_PRECISION is True
        """,
        tmp_path,
    )
    _assert_success(result)


@pytest.mark.parametrize("config", [None, pytest.param("missing.yaml", marks=pytest.mark.slow)])
def test_import_has_no_stdout(tmp_path, config):
    result = _run("import lunarlearn.core", tmp_path, config, block_cupy=False)

    _assert_success(result)
    assert result.stdout == ""


@pytest.mark.slow
def test_import_applies_config_seed_once(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("seed: 17\n", encoding="utf-8")

    result = _run(
        """
        from unittest.mock import patch
        import numpy as np

        with patch.object(np.random, "seed", wraps=np.random.seed) as seed:
            import lunarlearn.core
            import lunarlearn.core.backend.backend
            seed.assert_called_once_with(17)

        np.testing.assert_array_equal(
            np.random.random(4), np.random.RandomState(17).random_sample(4)
        )
        """,
        tmp_path,
    )
    _assert_success(result)


@pytest.mark.gpu
def test_cpu_import_defers_cupy_seed_and_context_until_first_gpu_use(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("device: cpu\nseed: 17\n", encoding="utf-8")
    result = _run(
        """
        from unittest.mock import patch
        import cupy
        import numpy as np

        # Initialize the driver for ctxGetCurrent without creating a context.
        assert cupy.cuda.runtime.getDeviceCount() > 0
        assert cupy.cuda.driver.ctxGetCurrent() == 0
        with patch.object(cupy.random, "seed", wraps=cupy.random.seed) as seed:
            from lunarlearn.core import use_gpu

            seed.assert_not_called()
            assert cupy.cuda.driver.ctxGetCurrent() == 0
            assert cupy.get_default_memory_pool().total_bytes() == 0
            use_gpu(warmup=False)
            seed.assert_called_once_with(17)
        expected = cupy.random.RandomState(17)
        np.testing.assert_array_equal(
            cupy.random.random_sample(4).get(), expected.random_sample(4).get()
        )
        """,
        tmp_path,
        block_cupy=False,
    )
    _assert_success(result)


@pytest.mark.gpu
def test_gpu_import_is_silent_and_starts_with_config_seed(tmp_path):
    (tmp_path / "lunar_config.yaml").write_text("device: gpu\nseed: 17\n", encoding="utf-8")
    result = _run(
        """
        import cupy
        import numpy as np
        from lunarlearn.core import get_device

        assert get_device() == "gpu"
        oracle = cupy.random.RandomState(17)
        np.testing.assert_array_equal(
            cupy.random.random_sample(4).get(), oracle.random_sample(4).get()
        )
        """,
        tmp_path,
        block_cupy=False,
    )
    _assert_success(result)
    assert result.stdout == ""


@pytest.mark.slow
def test_packages_and_cpu_backend_work_without_cupy(tmp_path):
    result = _run(
        f"""
        import importlib
        import lunarlearn

        for suffix in {_PACKAGES!r}:
            importlib.import_module(f"lunarlearn.{{suffix}}" if suffix else "lunarlearn")

        from lunarlearn.core import get_device, gpu_available, use_gpu

        assert get_device() == "cpu"
        assert gpu_available() is False
        try:
            use_gpu()
        except ImportError as exc:
            assert "CuPy" in str(exc) and "install" in str(exc)
        else:
            raise AssertionError("use_gpu must raise ImportError without CuPy")
        """,
        tmp_path,
    )
    _assert_success(result)


def test_missing_env_config_warns(tmp_path):
    result = _run(
        """
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import lunarlearn.core

        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert len(messages) == 1, messages
        assert "LUNAR_CONFIG" in messages[0] and "missing.yaml" in messages[0]
        """,
        tmp_path,
        "missing.yaml",
    )
    _assert_success(result)


@pytest.mark.parametrize(("device", "warning_count"), [("gpu", 1), ("cpu", 0)])
def test_gpu_config_without_cupy_warns_and_uses_cpu(tmp_path, device, warning_count):
    (tmp_path / "lunar_config.yaml").write_text(f"device: {device}\n", encoding="utf-8")
    result = _run(
        f"""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from lunarlearn.core import get_device

        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert get_device() == "cpu"
        assert len(messages) == {warning_count}, messages
        assert all("CuPy" in message and "CPU" in message for message in messages)
        """,
        tmp_path,
    )
    _assert_success(result)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_cupy_without_a_visible_device(tmp_path, device):
    (tmp_path / "lunar_config.yaml").write_text(f"device: {device}\n", encoding="utf-8")
    result = _run(
        f"""
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import warnings
        import cupy
        import numpy as np
        from unittest.mock import patch

        with warnings.catch_warnings(record=True) as caught, patch.object(
            cupy.cuda.runtime, "getDeviceCount", wraps=cupy.cuda.runtime.getDeviceCount
        ) as count:
            warnings.simplefilter("always")
            from lunarlearn.core.backend import backend
            if {device!r} == "cpu":
                count.assert_not_called()
        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert len(messages) == int({device!r} == "gpu"), messages
        assert all("CUDA device" in message and "CPU" in message for message in messages)
        assert backend.gpu_available() is False
        assert backend.get_device() == "cpu"
        try:
            backend.use_gpu(warmup=False)
        except RuntimeError as exc:
            assert "CUDA device" in str(exc)
        else:
            raise AssertionError("use_gpu accepted an unavailable GPU")
        assert backend.get_device() == "cpu" and backend.xp is np
        """,
        tmp_path,
        block_cupy=False,
    )
    _assert_success(result)


def test_explicit_config_path_must_exist(tmp_path):
    from lunarlearn.core.backend.config import load_yaml_config

    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_yaml_config(tmp_path / "missing.yaml")


def test_cli_config_path_must_exist(tmp_path, monkeypatch):
    from lunarlearn.core.backend.config import load_config

    monkeypatch.setattr("sys.argv", ["app.py", "--config", str(tmp_path / "missing.yaml")])

    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("device: cuda", r"device .*'cpu' or 'gpu'.*'cuda'"),
        ("device: null", r"device .*'cpu' or 'gpu'.*None"),
        ("device: 0", r"device .*'cpu' or 'gpu'.*0"),
        ("seed: null", r"seed .*integer.*None"),
        ("seed: abc", r"seed .*integer.*'abc'"),
        ("seed: true", r"seed .*integer.*True"),
        ("seed: -1", r"seed .*integer.*-1"),
        ("seed: 4294967296", r"seed .*integer.*4294967296"),
        ('mixed_precision: "false"', r"mixed_precision .*true or false.*'false'"),
        ("autograd: null", r"autograd .*true or false.*None"),
        ("- device\n- seed", r"mapping.*list"),
        ("[]", r"mapping.*list"),
        ("cpu", r"mapping.*str"),
    ],
)
def test_config_rejects_invalid_values(tmp_path, text, message):
    from lunarlearn.core.backend.config import load_yaml_config

    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=message) as error:
        load_yaml_config(path)
    assert "invalid.yaml" in str(error.value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", {}),
        ("device: GPU", {"device": "GPU"}),
        ("seed: 0", {"seed": 0}),
        ("seed: 4294967295", {"seed": 4294967295}),
        ("mixed_precision: yes\nautograd: no", {"mixed_precision": True, "autograd": False}),
    ],
)
def test_config_accepts_valid_values(tmp_path, text, expected):
    from lunarlearn.core.backend.config import load_yaml_config

    path = tmp_path / "valid.yaml"
    path.write_text(text, encoding="utf-8")

    assert load_yaml_config(path) == expected
