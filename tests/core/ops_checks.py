"""Shared backend setup for the operation test groups."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

OPS_DEVICE = os.environ.get("LUNARLEARN_OPS_DEVICE", "cpu")


@pytest.fixture(scope="module")
def ops_backend():
    """Check that operation tests imported the backend for the requested device."""
    from lunarlearn.core.backend import backend

    assert backend.get_device() == OPS_DEVICE
    assert backend.DTYPE == backend.xp.float64
    assert backend.is_grad_enabled()
    assert not backend.MIXED_PRECISION
    return backend


def run_gpu_suite(test_file, tmp_path):
    """Run the group's cases together in a fresh process configured for CuPy."""
    config = tmp_path / "ops_gpu.yaml"
    config.write_text(
        "device: gpu\ndtype: float64\nmixed_precision: false\nautograd: true\nseed: 997\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "LUNAR_CONFIG": str(config),
        "LUNARLEARN_OPS_DEVICE": "gpu",
        "PYTHONPATH": str(root),
        "PYTHONIOENCODING": "utf-8",
    }
    # The root conftest configures the main suite for CPU. Exclude the GPU
    # launcher in the child so it collects just the cases shared with CPU.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-m",
            "not gpu",
            "-q",
            "-rx",
            "--tb=short",
            str(Path(test_file).resolve()),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    print(result.stdout, end="")
