"""Exercise the CUDA lesson and its timing export in a fresh interpreter."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import assert_close_torch, to_torch

_SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "gpu_kernels.py"


@pytest.mark.slow
def test_no_gpu_message():
    # Windows drops empty environment values. -1 explicitly hides every device.
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--quick"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "CuPy" in result.stderr and "GPU" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_softmax_variants(gpu, dtype):
    from examples.gpu_kernels import _softmax

    values, upstream = np.random.default_rng(42).normal(size=(2, 3, 5, 7)).astype(dtype)
    values[0, 0, :4] = [1000, 1000, -1000, -np.inf]
    x = to_torch(values, requires_grad=True)
    p = x.softmax(-1)
    p.backward(to_torch(upstream))
    for direction, args, variants in _softmax(gpu, gpu.asarray(values), gpu.asarray(upstream)):
        for fn in variants:
            assert_close_torch(fn(*args), p if direction == "forward" else x.grad)


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_kernel_example(tmp_path, gpu):
    output = tmp_path / "timings.json"
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--quick", "--repeats", "2", "--output", str(output)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    doc = json.loads(output.read_text(encoding="utf-8"))
    assert doc["gpu"]["name"] and doc["cpu"]["model"] and doc["code"] != "unknown"
    assert doc["gpu"]["cupy"] == gpu.__version__
    assert doc["repeats"] == 2

    expected = {
        (op, direction, n, version)
        for n in (1024, 65536)
        for op in ("relu", "gelu", "softmax", "layernorm", "adam", "im2col")
        for direction in (("step",) if op == "adam" else ("forward", "backward"))
        for version in ("cupy", "fuse", "kernel")
    }
    for row in doc["timings"]:
        op, direction, n, version = (row[k] for k in ("op", "direction", "elements", "version"))
        expected.remove((op, direction, n, version))
        ms = row["median_ms"]
        if op == "im2col" and version == "fuse":
            assert ms is None
        else:
            assert math.isfinite(ms) and ms > 0
    assert not expected
    # The script prints this only after checking every output, including Adam's moments.
    assert "All variants agree" in result.stdout
