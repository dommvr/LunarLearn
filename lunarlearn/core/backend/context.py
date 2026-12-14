"""Temporary device and precision settings for the LunarLearn backend."""

import numpy as np

import lunarlearn.core.backend.backend as backend


class _BackendScope:
    """Keep one snapshot per entry so the same scope can be nested."""

    def __init__(self):
        self._stack = []

    def __enter__(self):
        self._stack.append((
            backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
            backend.GLOBAL_DTYPE, backend.MIXED_PRECISION,
        ))
        try:
            return self._apply()
        except BaseException:
            # Python calls __exit__ only if __enter__ returned successfully.
            self._restore()
            raise

    def _restore(self):
        (
            backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
            backend.GLOBAL_DTYPE, backend.MIXED_PRECISION,
        ) = self._stack.pop()
        if backend.is_gpu():
            backend._apply_pending_seed()

    def __exit__(self, exc_type, exc_value, tb):
        self._restore()


def _set_precision(dtype):
    """Accept NumPy and CuPy dtype objects as well as the backend's string names."""
    if isinstance(dtype, (type, np.dtype)):
        dtype = np.dtype(dtype).name
    backend.set_dtype(dtype)


class gpu_scope(_BackendScope):
    """Temporarily select CuPy without warming up GPU kernels.

    Returns:
        module: The CuPy module on entry.

    Raises:
        RuntimeError: If CuPy or a CUDA device is unavailable.
    """

    def _apply(self):
        if not backend.gpu_available():
            raise RuntimeError("GPU unavailable. Check CuPy and the CUDA device or use 'cpu'.")
        backend.use_gpu(warmup=False)
        return backend.xp


class mixed_precision(_BackendScope):
    """Temporarily enable or disable mixed precision.

    Args:
        enabled (bool): Whether to enable mixed precision. Defaults to True.

    Returns:
        bool: The active mixed precision flag on entry.
    """

    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled

    def _apply(self):
        backend.set_mixed_precision(self.enabled)
        return backend.MIXED_PRECISION


class precision_scope(_BackendScope):
    """Temporarily select the default floating-point dtype.

    Args:
        dtype (str or dtype): 'float32' (default), 'float64' or the corresponding type.

    Returns:
        type: The active default dtype on entry.

    Raises:
        ValueError: If the default dtype is unsupported, including float16.
    """

    def __init__(self, dtype="float32"):
        super().__init__()
        self.new_dtype = dtype

    def _apply(self):
        _set_precision(self.new_dtype)
        return backend.DTYPE


class precision_and_device(_BackendScope):
    """Temporarily select a device and default floating-point dtype.

    Args:
        device (str, optional): 'cpu', 'gpu' or 'cuda'. None keeps the device at entry.
        dtype (str or dtype, optional): 'float32', 'float64' or the corresponding
            type. None keeps the dtype at entry.

    Returns:
        tuple: The active array module and default dtype on entry.

    Raises:
        ValueError: If the device name or dtype is unsupported.
        ImportError: If a GPU is requested without CuPy.
        RuntimeError: If CUDA cannot access the requested GPU.
    """

    def __init__(self, device=None, dtype=None):
        super().__init__()
        self.device = device
        self.dtype = dtype

    def _apply(self):
        if self.dtype is not None:
            _set_precision(self.dtype)
        if self.device is not None:
            if backend.normalize_device(self.device) == "gpu":
                backend.use_gpu(warmup=False)
            else:
                backend.use_cpu()
        return backend.xp, backend.DTYPE
