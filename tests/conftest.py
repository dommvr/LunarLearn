"""Reproducible test defaults and opt-in LunarLearn and GPU fixtures."""

import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

# Isolate tests from user settings. Starting in float32 makes the lunar fixture's
# switch to float64 expose any defaults captured at import time (K-004).
os.environ["LUNAR_CONFIG"] = str(Path(__file__).resolve().with_name("lunar_config.yaml"))

_SEED = 997
_BACKEND_STATE = (
    "xp",
    "USING",
    "SEED",
    "_CUPY_SEED_PENDING",
    "DTYPE",
    "C_DTYPE",
    "GLOBAL_DTYPE",
    "MIXED_PRECISION",
    "CUSTOM_KERNELS",
    "SCALING_FACTOR",
    "AUTOGRAD_ENABLED",
)


@pytest.fixture(autouse=True)
def seed_rngs():
    """Start each test with a fixed seed for the CPU random generators."""
    import torch

    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.random.default_generator.manual_seed(_SEED)


@pytest.fixture
def lunar():
    """Provide lunarlearn.core on CPU in float64 and restore runtime state."""
    rng_state = np.random.get_state()
    try:
        from lunarlearn import core
        from lunarlearn.core.backend import backend

        state = {name: getattr(backend, name) for name in _BACKEND_STATE}
        try:
            backend.use_cpu()
            backend.SEED = _SEED
            np.random.seed(_SEED)
            backend.set_dtype("float64")
            backend.set_mixed_precision(False)
            with backend.enabled_grad():
                yield core
        finally:
            # Restore the exact previous dtypes and device without reseeding or warming up.
            for name, value in state.items():
                setattr(backend, name, value)
    finally:
        np.random.set_state(rng_state)


@lru_cache(maxsize=1)
def _cupy_status():
    try:
        import cupy
    except (ImportError, OSError, RuntimeError) as exc:
        return None, f"CuPy is unavailable: {exc}"

    try:
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return cupy, None
    except (cupy.cuda.runtime.CUDARuntimeError, OSError, RuntimeError) as exc:
        return None, f"CuPy cannot access CUDA: {exc}"
    return None, "CuPy found no CUDA devices"


@pytest.fixture
def gpu():
    """Provide seeded CuPy or skip when CuPy cannot access a GPU."""
    cupy, skip_reason = _cupy_status()
    if skip_reason is not None:
        pytest.skip(skip_reason)
    cupy.random.seed(_SEED)
    return cupy


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    """Skip selected GPU tests if CuPy or a CUDA device is unavailable."""
    gpu_items = [item for item in items if item.get_closest_marker("gpu")]
    if gpu_items:
        _, skip_reason = _cupy_status()
        if skip_reason is not None:
            skip = pytest.mark.skip(reason=skip_reason)
            for item in gpu_items:
                item.add_marker(skip)
