"""Optional CUDA kernels operating on CuPy arrays."""

import numpy as np

from lunarlearn.core.backend import backend


def usable(*arrays):
    """Check kernel eligibility from metadata alone.

    Args:
        *arrays: Input and output arrays, of any shape.

    Returns:
        bool: True if kernels are enabled and all arrays are on the GPU
        with the same float32 or float64 dtype.
    """
    if not backend.CUSTOM_KERNELS or not arrays or backend.device_of(arrays[0]) != "gpu":
        return False
    dtype = arrays[0].dtype
    return dtype in (np.float32, np.float64) and all(
        backend.device_of(a) == "gpu" and a.dtype == dtype for a in arrays[1:]
    )
