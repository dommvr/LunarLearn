"""Optional CUDA kernels operating on CuPy arrays."""

import math
from functools import cache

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


# Fuse both moving averages, decoupled weight decay and the bias-corrected
# update. Keeping m and v in registers avoids intermediate arrays. The output
# arguments alias their inputs, so each thread reads and writes one element.
@cache
def _adam_kernel():
    import cupy

    return cupy.ElementwiseKernel(
        "T w, T g, T m, T v, L lr, T b1, T b2, T one_minus_b1, T one_minus_b2, "
        "T c1, T sqrt_c2, T eps, T wd, T lr_scale",
        "T weight, T first, T second",
        """
        first = b1 * m + one_minus_b1 * g;
        second = b2 * v + one_minus_b2 * (g * g);
        const auto rate = lr * lr_scale;
        T updated = w;
        if (wd != 0) updated -= rate * wd * w;
        weight = updated - (rate / c1) * first / (sqrt(second) / sqrt_c2 + eps);
        """,
        "lunarlearn_adam_step",
    )


def adam_step(w, g, m, v, lr, beta1, beta2, epsilon, weight_decay, step, lr_scale=1.0):
    """Update Adam weights and moments in place on the GPU.

    Args:
        w, g, m, v (cupy.ndarray): Weights, gradient and two moments of
            the same shape and dtype (float32 or float64).
        lr (float or 0-D array): Base learning rate.
        beta1, beta2 (float): Moment decay rates.
        epsilon (float): Stability term added after the square root.
        weight_decay (float): Decoupled decay applied before the update.
        step (int): One-based update count for this parameter.
        lr_scale (float): Multiply lr by this factor for both decay and
            the adaptive update. Defaults to 1.0.

    Returns:
        None. The gradient is read only.
    """
    import cupy

    # L is inferred from an array. Keep device rates on the GPU even if the
    # scheduler chose a different dtype, and give host scalars a known type.
    if not isinstance(lr, cupy.ndarray):
        lr = cupy.asarray(lr, dtype=w.dtype)
    c1 = 1 - beta1 ** step
    sqrt_c2 = math.sqrt(1 - beta2 ** step)
    _adam_kernel()(w, g, m, v, lr, beta1, beta2, 1 - beta1, 1 - beta2,
                   c1, sqrt_c2, epsilon, weight_decay, lr_scale, w, m, v)
