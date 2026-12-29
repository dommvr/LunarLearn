"""Select NumPy or CuPy and configure precision at runtime.

Import the backend module once. Read its settings inside each factory so
later calls to use_cpu(), use_gpu() or set_dtype() affect new arrays.

    >>> import lunarlearn.core.backend.backend as backend
    >>> from lunarlearn.core import precision_scope
    >>> def zeros(shape, dtype=None):
    ...     xp = backend.xp
    ...     dtype = backend.DTYPE if dtype is None else dtype
    ...     return xp.zeros(shape, dtype=dtype)
    >>> with precision_scope("float32"):
    ...     values = zeros((2, 3))
    >>> with precision_scope("float64"):
    ...     print(values.dtype, zeros((2, 3)).dtype)
    float32 float64

For existing arrays, use backend.get_array_module(*arrays) to compute on
their device even after a switch. Read flags such as backend.MIXED_PRECISION
at the point of use.
"""

from __future__ import annotations

import warnings
import numpy as _np
from contextlib import contextmanager
from contextvars import ContextVar
from lunarlearn.core.backend.config import CONFIG, _validate_config


# ---------------------------
# Optional GPU backend (CuPy)
# ---------------------------
try:
    import cupy as _cp
    _CUPY_AVAILABLE = True
except Exception:
    _cp = None
    _CUPY_AVAILABLE = False


# ---------------------------
# Public runtime state (globals)
# ---------------------------
xp = _np                       # current array module (NumPy or CuPy)
USING = "cpu"                  # "cpu" | "gpu"
SEED = CONFIG.get("seed", 997)
_CUPY_SEED_PENDING = False
_gpu_recorders = ContextVar("gpu_recorders", default=())
CUSTOM_KERNELS = True

# Dtypes
DTYPE = _np.float32            # master/FP32
C_DTYPE = _np.float16          # compute/FP16 for mixed precision (cast-at-edges)
GLOBAL_DTYPE = _np.float32     # default dtype for new tensors

# Mixed precision & scaling
MIXED_PRECISION = CONFIG.get("mixed_precision", False)
SCALING_FACTOR = CONFIG.get("scaling_factor", 1024)

# Autograd switch
AUTOGRAD_ENABLED = CONFIG.get("autograd", True)
_CHECKPOINT_NO_GRAD = False    # True if checkpoint, not the user, switched autograd off


# ===========================
# Introspection / utilities
# ===========================
def gpu_available() -> bool:
    """Return True if CuPy is importable and at least one GPU is accessible."""
    if not _CUPY_AVAILABLE:
        return False
    try:
        return _cp.cuda.runtime.getDeviceCount() > 0
    except _cp.cuda.runtime.CUDARuntimeError:
        return False


def normalize_device(device: str) -> str:
    """Return the canonical device name for a case-insensitive string.

    Args:
        device (str): 'cpu', 'gpu' or the 'cuda' alias.

    Returns:
        str: 'cpu' or 'gpu'.

    Raises:
        ValueError: If the device name is unsupported.
    """
    if isinstance(device, str):
        name = device.lower()
        if name == "cpu":
            return "cpu"
        if name in ("gpu", "cuda"):
            return "gpu"
    raise ValueError(f"device must be 'cpu', 'gpu' or 'cuda', got {device!r}")


def is_array(value) -> bool:
    """Return True if value is a NumPy or CuPy array of any shape."""
    return isinstance(value, _np.ndarray) or (_CUPY_AVAILABLE and isinstance(value, _cp.ndarray))


def device_of(array) -> str:
    """Return 'gpu' for a CuPy array and 'cpu' for any other value."""
    return "gpu" if _CUPY_AVAILABLE and isinstance(array, _cp.ndarray) else "cpu"


def _device_id(module):
    """Return the current CUDA device number for CuPy, or None for NumPy.

    Together with the module, it tells on which device new arrays are created.
    Caches of arrays need both in their key.
    """
    return None if module is _np else module.cuda.Device().id


_MIXED_DEVICE_ERROR = (
    "Expected all tensors on the same device, got cpu and gpu. "
    "Move them with Tensor.to(device)."
)


def get_array_module(*arrays):
    """Select the array module from the inputs, independent of the current device.

    Args:
        *arrays: NumPy or CuPy arrays of any shape. Non-array values are ignored.

    Returns:
        module: NumPy or CuPy, defaulting to the current backend for scalar inputs.

    Raises:
        RuntimeError: If arrays from both devices are present.
    """
    module = None
    for array in arrays:
        if isinstance(array, _np.ndarray):
            current = _np
        elif _CUPY_AVAILABLE and isinstance(array, _cp.ndarray):
            current = _cp
        else:
            continue
        if module is not None and current is not module:
            raise RuntimeError(_MIXED_DEVICE_ERROR)
        module = current
    return xp if module is None else module


def _require_gpu():
    if not _CUPY_AVAILABLE:
        raise ImportError("CuPy is not installed. Run `pip install cupy` to use GPU.")
    if not gpu_available():
        raise RuntimeError("No CUDA device is available. Check the GPU and driver or use 'cpu'.")


def _apply_pending_seed():
    """Seed CuPy once and let checkpoints start recording before the first draw."""
    global _CUPY_SEED_PENDING
    if _CUPY_SEED_PENDING:
        _cp.random.seed(SEED)
        _CUPY_SEED_PENDING = False
    for start_recording in _gpu_recorders.get():
        start_recording()


def to_device(array, device: str):
    """Move an array without changing the current backend.

    Args:
        array (array-like): Input of any shape.
        device (str): Destination 'cpu', 'gpu' or 'cuda'.

    Returns:
        ndarray: An array of the same shape and dtype. Arrays already on the
        requested device are returned unchanged.

    Raises:
        ValueError: If the device name is unsupported.
        ImportError: If the destination requires CuPy and it is missing.
        RuntimeError: If the destination is GPU and CUDA sees no device.
    """
    if normalize_device(device) == "gpu":
        _require_gpu()
        _apply_pending_seed()
        return array if device_of(array) == "gpu" else _cp.asarray(array)
    if device_of(array) == "gpu":
        return _cp.asnumpy(array)
    return array if isinstance(array, _np.ndarray) else _np.asarray(array)


def is_gpu() -> bool:
    """Return True if current backend is GPU (CuPy)."""
    return USING == "gpu"


def device_name() -> str:
    """Human-readable device name."""
    if is_gpu() and _cp is not None:
        try:
            dev_id = _cp.cuda.Device().id
            props = _cp.cuda.runtime.getDeviceProperties(dev_id)
            name = props.get("name", b"GPU").decode(errors="ignore")
            return f"GPU:{dev_id} ({name})"
        except Exception:
            return "GPU (CuPy)"
    return "CPU (NumPy)"


def get_device() -> str:
    """Return current device string: 'cpu' or 'gpu'."""
    return USING


def memory_info():
    """
    Return a tuple (free_bytes, total_bytes) if available.

    - On GPU: uses CuPy runtime memGetInfo.
    - On CPU: returns (None, None) as a placeholder (no psutil dependency).
    """
    if is_gpu() and _cp is not None:
        try:
            free_b, total_b = _cp.cuda.runtime.memGetInfo()
            return int(free_b), int(total_b)
        except Exception:
            return None, None
    return None, None


def synchronize():
    """Block until all queued ops on the current device are complete."""
    if is_gpu() and _cp is not None:
        try:
            _cp.cuda.Stream.null.synchronize()
        except Exception:
            pass


# ===========================
# Backend switching
# ===========================
def _set_globals_for_numpy():
    global xp, USING
    xp = _np
    USING = "cpu"


def _set_globals_for_cupy():
    global xp, USING
    xp = _cp
    USING = "gpu"


# Device auto-select from config
def _auto_select_device():
    device = CONFIG.get("device", "cpu").lower()
    if device == "gpu":
        if gpu_available():
            use_gpu(warmup=False)
            return
        reason = "no CUDA device is available" if _CUPY_AVAILABLE else "CuPy is not available"
        warnings.warn(
            f"The config sets device to 'gpu', but {reason}. Using CPU instead. "
            "Check the GPU setup or set device to 'cpu'.",
            stacklevel=2,
        )
    use_cpu()


def warmup_cupy(iterations: int = 3, size: int = 512):
    """
    Warm up CUDA context & JIT caches for fair timing and consistent first-run performance.
    """
    if not (is_gpu() and _cp is not None):
        return
    # Warm up the kernels without consuming values from the user's RNG.
    a = _cp.ones((size, size), dtype=_cp.float32)
    b = _cp.ones((size, size), dtype=_cp.float32)
    for _ in range(iterations):
        _ = a @ b
        _ = a * b
    synchronize()


def use_gpu(warmup: bool = True):
    """Switch to CuPy, applying any seed requested while on CPU once.

    Further switches preserve both random number generators' state.

    Args:
        warmup (bool): Warm up CUDA kernels after switching. Defaults to True.

    Raises:
        ImportError: If CuPy is not installed.
        RuntimeError: If CUDA cannot access a GPU.
    """
    global xp, USING
    _require_gpu()
    _apply_pending_seed()
    previous = xp, USING
    _set_globals_for_cupy()
    if warmup:
        try:
            warmup_cupy()
        except BaseException:
            # CuPy has already consumed the pending seed. Only undo the switch.
            xp, USING = previous
            raise


def use_cpu():
    """Switch to NumPy and preserve its random number generator state."""
    _set_globals_for_numpy()


# ===========================
# Runtime configuration
# ===========================
def _rng_state():
    """Snapshot NumPy and give both CuPy continuations the same new seed."""
    algorithm, keys, pos, has_gauss, cached = _np.random.get_state()
    cupy_seed = None
    if not _CUPY_SEED_PENDING and gpu_available():
        # cuRAND does not expose its full generator state.
        cupy_seed = int(_cp.random.randint(0, 2**31 - 1).item())
        _cp.random.seed(cupy_seed)
    return {
        "numpy": {"algorithm": algorithm, "keys": keys, "pos": pos,
                  "has_gauss": has_gauss, "cached_gaussian": cached},
        "seed": SEED,
        "cupy_seed_pending": _CUPY_SEED_PENDING,
        "cupy_seed": cupy_seed,
    }


def _checked_rng_state(state):
    """Check the MT19937 layout and seed ranges without consuming random numbers."""
    if not isinstance(state, dict) or set(state) != {"numpy", "seed", "cupy_seed_pending", "cupy_seed"}:
        raise ValueError("Invalid rng checkpoint fields")
    saved = state["numpy"]
    if not isinstance(saved, dict) or set(saved) != {"algorithm", "keys", "pos", "has_gauss", "cached_gaussian"}:
        raise ValueError("Invalid rng.numpy checkpoint fields")
    keys = saved["keys"]
    if (saved["algorithm"] != "MT19937" or not isinstance(keys, _np.ndarray)
            or keys.dtype != _np.uint32 or keys.shape != (624,)
            or type(saved["pos"]) is not int or not 0 <= saved["pos"] <= 624
            or type(saved["has_gauss"]) is not int or saved["has_gauss"] not in (0, 1)
            or not isinstance(saved["cached_gaussian"], float)):
        raise ValueError("Invalid rng.numpy MT19937 state")
    for name in ("seed", "cupy_seed"):
        value = state[name]
        if name == "cupy_seed" and value is None:
            continue
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError(f"Expected rng.{name} in [0, 2**32), got {value!r}")
    if type(state["cupy_seed_pending"]) is not bool:
        raise ValueError("Expected a boolean rng.cupy_seed_pending")
    return saved["algorithm"], keys, saved["pos"], saved["has_gauss"], saved["cached_gaussian"]


def _set_rng_state(state):
    """Restore NumPy state and the saved CuPy seed, if available.

    Apply a pending seed immediately on GPU so direct CuPy draws use it.
    On CPU leave it pending until the first GPU use to avoid starting CUDA.
    """
    global SEED, _CUPY_SEED_PENDING
    _np.random.set_state(_checked_rng_state(state))
    SEED = state["seed"]
    _CUPY_SEED_PENDING = state["cupy_seed_pending"]
    if is_gpu():
        _apply_pending_seed()
    if state["cupy_seed"] is not None and gpu_available():
        _cp.random.seed(state["cupy_seed"])


def set_seed(seed: int):
    """Seed NumPy and apply the same seed to CuPy on the next GPU use.

    On GPU both generators are seeded immediately. On CPU the first switch
    or transfer to GPU applies the latest seed without starting CUDA here.

    Args:
        seed (int): Seed in [0, 2**32).

    Raises:
        ValueError: If the seed is outside the supported range.
    """
    global SEED, _CUPY_SEED_PENDING
    seed = int(seed)
    _np.random.seed(seed)
    SEED = seed
    _CUPY_SEED_PENDING = True
    if is_gpu():
        _apply_pending_seed()


def set_float(float_: str = "float32"):
    """
    Backward-compat alias for dtype selection.
    Prefer `set_dtype("float32" | "float64")`.
    """
    set_dtype(float_)


def set_dtype(dtype: str = "float32"):
    """
    Set master DTYPE and GLOBAL_DTYPE to float32 or float64.
    """
    global DTYPE, GLOBAL_DTYPE
    if dtype not in ("float32", "float64"):
        raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}")
    if is_gpu() and _cp is not None:
        DTYPE = _cp.float32 if dtype == "float32" else _cp.float64
        GLOBAL_DTYPE = DTYPE
    else:
        DTYPE = _np.float32 if dtype == "float32" else _np.float64
        GLOBAL_DTYPE = DTYPE


def set_compute_float(dtype: str = "float16"):
    """
    Set compute dtype (C_DTYPE) used for mixed precision casting at compute boundaries.
    Typically 'float16'. (BF16 can be added later.)
    """
    global C_DTYPE
    if dtype not in ("float16",):
        raise ValueError("Only 'float16' is supported currently.")
    if is_gpu() and _cp is not None:
        C_DTYPE = _cp.float16
    else:
        C_DTYPE = _np.float16


def set_mixed_precision(enabled: bool = True):
    """Enable/disable mixed precision casting."""
    global MIXED_PRECISION
    MIXED_PRECISION = bool(enabled)


def set_scaling_factor(scale: float = 1024):
    """Set loss scaling factor used by dynamic/static loss scalers."""
    global SCALING_FACTOR
    SCALING_FACTOR = float(scale)


def apply_config(config: dict) -> None:
    """Apply runtime settings, restoring the previous state on failure.

    Args:
        config (dict): Settings from `load_config()` or a subset of them.
            Omitted settings keep their current values. A GPU request is
            explicit and requires an accessible CUDA device.

    Raises:
        ValueError: If a setting has an invalid value.
        TypeError: If the scaling factor cannot be converted to a number.
        ImportError: If GPU was requested without CuPy.
        RuntimeError: If CUDA cannot access the requested GPU.
    """
    global xp, USING, DTYPE, C_DTYPE, GLOBAL_DTYPE, MIXED_PRECISION
    global AUTOGRAD_ENABLED, SCALING_FACTOR, SEED, _CUPY_SEED_PENDING

    _validate_config(config, "apply_config")
    previous = (
        xp, USING, DTYPE, C_DTYPE, GLOBAL_DTYPE, MIXED_PRECISION,
        AUTOGRAD_ENABLED, SCALING_FACTOR, SEED, _CUPY_SEED_PENDING,
    )
    numpy_state = _np.random.get_state() if "seed" in config else None
    try:
        if "dtype" in config:
            set_dtype(config["dtype"])
        if "mixed_precision" in config:
            set_mixed_precision(config["mixed_precision"])
        if "autograd" in config:
            AUTOGRAD_ENABLED = config["autograd"]
        if "scaling_factor" in config:
            set_scaling_factor(config["scaling_factor"])
        if "device" in config:
            if config["device"].lower() == "gpu":
                # An explicit seed supersedes any pending CPU seed.
                if "seed" in config:
                    _CUPY_SEED_PENDING = False
                use_gpu(warmup=False)
            else:
                use_cpu()
        # Reseeding discards the old sequence, so do it only after all other settings succeed.
        if "seed" in config:
            set_seed(config["seed"])
    except BaseException:
        (
            xp, USING, DTYPE, C_DTYPE, GLOBAL_DTYPE, MIXED_PRECISION,
            AUTOGRAD_ENABLED, SCALING_FACTOR, SEED, _CUPY_SEED_PENDING,
        ) = previous
        if numpy_state is not None:
            _np.random.set_state(numpy_state)
        raise


# ===========================
# Kernel selection and autograd guards
# ===========================
def set_custom_kernels(enabled: bool):
    """Choose whether supported GPU operations may use custom kernels.

    Args:
        enabled (bool): False selects the standard CuPy implementation.
            CPU operations always use NumPy.
    """
    global CUSTOM_KERNELS
    CUSTOM_KERNELS = bool(enabled)


@contextmanager
def custom_kernels(enabled: bool = True):
    """Temporarily select GPU kernels and restore the previous setting on exit.

    Args:
        enabled (bool): Allow custom kernels where available. Defaults to True.

    Yields:
        None. The setting is shared by all threads.
    """
    previous = CUSTOM_KERNELS
    set_custom_kernels(enabled)
    try:
        yield
    finally:
        set_custom_kernels(previous)


def is_grad_enabled() -> bool:
    """Return whether autograd recording is enabled."""
    return AUTOGRAD_ENABLED


@contextmanager
def _grad_mode(enabled, by_checkpoint=False):
    """
    Switch autograd in this block and restore the previous mode on exit.

    The forward pass of `checkpoint` builds no graph, but it still records which inputs need
    a gradient. A no_grad() block inside the segment has to cut that path too, and
    AUTOGRAD_ENABLED alone is False in both cases. The innermost block decides.

    Args:
        enabled (bool): Whether operations build a graph.
        by_checkpoint (bool): Whether `checkpoint` switches autograd off for its forward
            pass. Defaults to False.
    """
    global AUTOGRAD_ENABLED, _CHECKPOINT_NO_GRAD
    previous = AUTOGRAD_ENABLED, _CHECKPOINT_NO_GRAD
    AUTOGRAD_ENABLED, _CHECKPOINT_NO_GRAD = enabled, by_checkpoint
    try:
        yield
    finally:
        AUTOGRAD_ENABLED, _CHECKPOINT_NO_GRAD = previous


def no_grad():
    """Return a context manager in which operations build no graph. Their results are constants."""
    return _grad_mode(False)


def enabled_grad():
    """Return a context manager in which operations build a graph, also inside no_grad()."""
    return _grad_mode(True)


# Initialize once before other modules read the backend state.
set_dtype(CONFIG.get("dtype", "float32"))
set_seed(SEED)
_auto_select_device()
