"""Optional CUDA kernels operating on CuPy arrays."""

import math
from functools import cache

import numpy as np

from lunarlearn.core.backend import backend


def usable(*arrays, allow_half=False):
    """Check kernel eligibility from metadata alone.

    Args:
        *arrays: Input and output arrays, of any shape.
        allow_half (bool): Also accept float16 for fusions computing in float32.

    Returns:
        bool: True if kernels are enabled and all arrays are on the GPU
        with a common supported dtype (float32 or float64 by default).
    """
    if not backend.CUSTOM_KERNELS or not arrays or backend.device_of(arrays[0]) != "gpu":
        return False
    dtype = arrays[0].dtype
    return (dtype in (np.float32, np.float64) or (allow_half and dtype == np.float16)) and all(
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


# Reduce centered squares, not E[x**2] - E[x]**2, which loses small
# variances around a large mean.
@cache
def _variance_kernel():
    import cupy

    return cupy.ReductionKernel(
        "T x, T mean, T eps, T n", "T var, T inv_std",
        "(x - mean) * (x - mean)", "a + b",
        "var = a / n, inv_std = T(1) / sqrt(var + eps)",
        "0", "lunarlearn_variance",
    )


# Save normalized values for backward while applying the affine transform.
@cache
def _normalize_kernel():
    import cupy

    return cupy.ElementwiseKernel(
        "T x, T mean, T inv_std, T scale, T shift", "T out, T x_hat",
        "x_hat = (x - mean) * inv_std; out = scale * x_hat + shift;",
        "lunarlearn_normalize",
    )


# Complex addition accumulates two independent sums in a single reduction:
# g = grad * scale in the real part and g * x_hat in the imaginary part.
@cache
def _projection_kernel():
    import cupy

    return cupy.ReductionKernel(
        "T grad, T scale, T x_hat, T n", "T avg, T projection",
        "complex<T>(grad * scale, grad * scale * x_hat)", "a + b",
        "avg = a.real() / n, projection = a.imag() / n",
        "complex<T>(0, 0)", "lunarlearn_projection", reduce_type="complex<T>",
    )


# Subtract the contributions through the mean and variance in one pass.
@cache
def _normalize_grad_kernel():
    import cupy

    return cupy.ElementwiseKernel(
        "T grad, T scale, T x_hat, T inv_std, T avg, T projection", "T dx",
        "dx = (grad * scale - avg - x_hat * projection) * inv_std;",
        "lunarlearn_normalize_grad",
    )


def normalize(x, scale, shift, mean, epsilon):
    """Apply affine normalization to nonempty CuPy arrays of one dtype.

    Args:
        x (cupy.ndarray): Input of arbitrary shape.
        scale, shift (cupy.ndarray): Affine parameters broadcastable to x.
        mean (cupy.ndarray): Mean of x with the last dimension retained.
        epsilon (float): Stabilizer under the square root.

    Returns:
        tuple: Output and standardized input shaped like x, then variance
        and inverse standard deviation shaped like mean.
    """
    import cupy

    # ReductionKernel returns only the first output. Supply both buffers.
    var, inv_std = cupy.empty_like(mean), cupy.empty_like(mean)
    _variance_kernel()(x, mean, epsilon, x.shape[-1], var, inv_std, axis=-1, keepdims=True)
    out, x_hat = _normalize_kernel()(x, mean, inv_std, scale, shift)
    return out, x_hat, var, inv_std


def normalize_grad(grad, scale, x_hat, inv_std):
    """Differentiate last-axis affine normalization with input-dependent statistics.

    Args:
        grad, x_hat (cupy.ndarray): Upstream gradient and standardized input.
        scale, inv_std (cupy.ndarray): Affine scale and inverse standard
            deviation broadcastable to grad.

    Returns:
        cupy.ndarray: Input gradient of the same shape and dtype as grad.
    """
    import cupy

    avg, projection = cupy.empty_like(inv_std), cupy.empty_like(inv_std)
    _projection_kernel()(grad, scale, x_hat, grad.shape[-1], avg, projection, axis=-1, keepdims=True)
    return _normalize_grad_kernel()(grad, scale, x_hat, inv_std, avg, projection)


def _window_usable(array, dimensions):
    """Keep raw indexing limited to contiguous arrays and positive int32 dimensions."""
    return (backend.CUSTOM_KERNELS and backend.device_of(array) == "gpu"
            and array.flags.c_contiguous and array.dtype in (np.float16, np.float32, np.float64)
            and all(0 < d <= 2**31 - 1 for d in dimensions))


_WINDOW_ARGS = ("raw T src, int32 N, int32 C, int32 H, int32 W, int32 KH, int32 KW, "
                "int32 OH, int32 OW, int32 SH, int32 SW, int32 DH, int32 DW")


# Each thread owns one pixel (c, y, x, n). Invert the window coordinates
# in offset order to reproduce slice addition without atomics or races.
@cache
def _col2im_kernel():
    import cupy

    return cupy.ElementwiseKernel(
        _WINDOW_ARGS, "S total",
        """
        ptrdiff_t q = i;
        int n = q % N; q /= N;
        int x = q % W; q /= W;
        int y = q % H;
        int c = q / H;
        S acc = 0;
        for (int ki = 0; ki < KH; ++ki) {
            int dy = y - ki * DH;
            if (dy < 0 || dy % SH != 0) continue;
            int h = dy / SH;
            if (h >= OH) continue;
            for (int kj = 0; kj < KW; ++kj) {
                int dx = x - kj * DW;
                if (dx < 0 || dx % SW != 0) continue;
                int w = dx / SW;
                if (w >= OW) continue;
                ptrdiff_t row = ((ptrdiff_t)c * KH + ki) * KW + kj;
                acc += (S)src[((row * OH + h) * OW + w) * N + n];
            }
        }
        total = acc;
        """, "lunarlearn_col2im",
    )


# Rotate a pair as a complex product, writing both coordinates in one pass.
# The transpose rotation uses the same cosine and the opposite sine.
@cache
def _rotary_kernel():
    import cupy

    @cupy.fuse(kernel_name="lunarlearn_rotary")
    def rotate(even, odd, cosine, sine, sign, real, imag):
        signed = sine * sign
        real[...] = even * cosine - odd * signed
        imag[...] = even * signed + odd * cosine

    return rotate


def rotary(x, cosine, sine, inverse=False):
    """Rotate adjacent features of a CuPy array of shape (..., length, 2 * pairs).

    Args:
        x (cupy.ndarray): Features or upstream gradient.
        cosine, sine (cupy.ndarray): Tables (length, pairs), at least float32.
        inverse (bool): Negate angles for backward. Defaults to False.

    Returns:
        cupy.ndarray: Rotated values with the shape and dtype of x.
    """
    import cupy

    out = cupy.empty_like(x)
    sign = cosine.dtype.type(-1 if inverse else 1)
    _rotary_kernel()(x[..., ::2], x[..., 1::2], cosine, sine, sign, out[..., ::2], out[..., 1::2])
    return out


# GELU = x * CDF(x). Recompute the CDF and its slope in registers during
# backward, avoiding a saved array and keeping the half-precision cube in float.
@cache
def _gelu_kernel(dtype, approximate, backward):
    import cupy
    from cupyx.scipy.special import erf

    compute = np.float64 if dtype == np.float64 else np.float32
    half, one = compute(0.5), compute(1)
    c, k = compute(math.sqrt(2 / math.pi)), compute(0.044715)
    three_k = compute(3 * 0.044715)
    inv_sqrt2 = compute(1 / math.sqrt(2))
    inv_sqrt_tau = compute(1 / math.sqrt(2 * math.pi))

    @cupy.fuse(kernel_name="lunarlearn_gelu")
    def apply(values, *args):
        x = values.astype(compute)
        if approximate:
            t = cupy.tanh(c * (x + k * x * x * x))
            cdf = half * (one + t)
            if backward:
                slope = inv_sqrt_tau * (one - t * t) * (one + three_k * x * x)
        else:
            cdf = half * (one + erf(x * inv_sqrt2))
            if backward:
                slope = inv_sqrt_tau * cupy.exp(-half * x * x)
        if backward:
            return (args[0] * (cdf + x * slope)).astype(dtype)
        return (x * cdf).astype(dtype)

    return apply


def gelu(x, approximate, grad=None):
    """Evaluate GELU or its vector-Jacobian product in a single pass.

    Args:
        x (cupy.ndarray): Floating input of any shape.
        approximate (bool): Use tanh instead of the exact Gaussian CDF.
        grad (cupy.ndarray, optional): Upstream gradient shaped like x.

    Returns:
        cupy.ndarray: Values or gradients in the shape and dtype of x.
    """
    apply = _gelu_kernel(x.dtype, approximate, grad is not None)
    return apply(x) if grad is None else apply(x, grad)


# exp(-abs(x)) never overflows. Its ratio to (1 + z)**2 retains the
# sigmoid derivative even when the positive tail rounds to one.
@cache
def _swish_kernel(dtype, backward):
    return _make_swish_kernel(dtype, backward, gated=False)


@cache
def _swiglu_kernel(dtype, backward):
    return _make_swish_kernel(dtype, backward, gated=True)


def _make_swish_kernel(dtype, backward, gated):
    import cupy

    compute = np.float64 if dtype == np.float64 else np.float32
    zero, one = compute(0), compute(1)

    @cupy.fuse(kernel_name="lunarlearn_swiglu" if gated else "lunarlearn_swish")
    def apply(values, *args):
        x = values.astype(compute)
        z = cupy.exp(-cupy.abs(x))
        d = one + z
        s = cupy.where(x >= zero, one, z) / d
        if backward:
            grad = args[-1].astype(compute)
            slope = s + x * z / (d * d)
            if gated:
                # y = swish(x) * b. Both partials share the same sigmoid.
                ga = grad * args[0] * slope
                gb = grad * x * s
                return ga.astype(dtype), gb.astype(dtype)
            return (grad * slope).astype(dtype)
        result = x * s
        if gated:
            result = result * args[0]
        return result.astype(dtype)

    return apply


def swish(x, grad=None):
    """Compute x * sigmoid(x) or its vector-Jacobian product.

    Args:
        x (cupy.ndarray): Floating input of any shape.
        grad (cupy.ndarray, optional): Upstream gradient shaped like x.

    Returns:
        cupy.ndarray: Values or gradients in the shape and dtype of x.
    """
    apply = _swish_kernel(x.dtype, grad is not None)
    return apply(x) if grad is None else apply(x, grad)


def swiglu(a, b, grad=None):
    """Compute swish(a) * b or both partial derivatives in one pass.

    Args:
        a, b (cupy.ndarray): Gate and value of equal shape and floating dtype.
        grad (cupy.ndarray, optional): Upstream gradient of that shape.

    Returns:
        cupy.ndarray or tuple: Product or (da, db) in the input shape and dtype.
    """
    apply = _swiglu_kernel(a.dtype, grad is not None)
    return apply(a, b) if grad is None else apply(a, b, grad)


# Scale and mask in one pass. Each reduction runs over keys only, so the
# (batch, heads, queries, keys) mask may be broadcast from a smaller array.
@cache
def _attention_kernel(dtype, masked):
    import cupy

    compute = np.float64 if dtype == np.float64 else np.float32
    zero, one, blocked = compute(0), compute(1), compute(-np.inf)

    @cupy.fuse(kernel_name="lunarlearn_attention_logits")
    def logits(x, scale, *mask):
        z = x.astype(compute) * scale
        return cupy.where(mask[0], z, blocked) if masked else z

    @cupy.fuse(kernel_name="lunarlearn_attention_exp")
    def shifted_exp(z, peak, *mask):
        # An empty row has peak -inf. Exponentiate only the selected shifts.
        shift = cupy.where(mask[0], z - peak, blocked) if masked else z - peak
        return cupy.exp(shift)

    @cupy.fuse(kernel_name="lunarlearn_attention_normalize")
    def normalize(e, total, *mask):
        p = e / cupy.where(total == zero, one, total)
        return cupy.where(mask[0], p, zero) if masked else p

    # Apply scale * (diag(p) - p p^T) without materializing the Jacobian.
    @cupy.fuse(kernel_name="lunarlearn_attention_product")
    def product(g, p, *mask):
        gp = g * p
        return cupy.where(mask[0], gp, zero) if masked else gp

    @cupy.fuse(kernel_name="lunarlearn_attention_grad")
    def project(g, p, dot, scale, *mask):
        dx = scale * p * (g - dot)
        return (cupy.where(mask[0], dx, zero) if masked else dx).astype(dtype)

    return logits, shifted_exp, normalize, product, project


def attention_scores(x, scale, mask, grad=None):
    """Compute masked softmax(scale * x) or its vector-Jacobian product.

    Args:
        x (cupy.ndarray): Raw scores (..., keys) or saved probabilities for backward.
        scale (float): Inverse square root of the head width.
        mask (cupy.ndarray or None): Broadcastable boolean keep mask.
        grad (cupy.ndarray, optional): Gradient of the weights, in the input dtype.

    Returns:
        cupy.ndarray: Probabilities in at least float32 or gradients in the
        original dtype. Fully masked rows are zero in both directions.
    """
    dtype = x.dtype if grad is None else grad.dtype
    scale = np.float64(scale) if dtype == np.float64 else np.float32(scale)
    logits, shifted_exp, normalize, product, project = _attention_kernel(dtype, mask is not None)
    keep = () if mask is None else (mask,)
    if grad is not None:
        dot = product(grad, x, *keep).sum(axis=-1, keepdims=True)
        return project(grad, x, dot, scale, *keep)
    z = logits(x, scale, *keep)
    e = shifted_exp(z, z.max(axis=-1, keepdims=True), *keep)
    return normalize(e, e.sum(axis=-1, keepdims=True), *keep)
