from functools import lru_cache

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import kernels


@lru_cache(maxsize=16)
def _rotary_angles(xp, device_id, start_pos, length, dim, dtype):
    """Return cos and sin of the angles p * 10000**(-2r/dim), each of shape (length, dim // 2).

    The angles depend only on the arguments, not on the data or on any weight.
    Every attention layer needs the same arrays in every step, so the cache
    computes them once. The key therefore holds everything that changes the
    result, including the array module and its device. The oldest entries are
    dropped, because decoding with a cache asks for new positions at each token.

    All callers share the returned arrays and must not modify them.
    """
    positions = xp.arange(start_pos, start_pos + length)[:, None]
    frequencies = 10000.0 ** (-xp.arange(0, dim, 2) / dim)
    angles = positions * frequencies
    cos = xp.cos(angles).astype(dtype)
    sin = xp.sin(angles).astype(dtype)
    if device_id is None:
        # NumPy can enforce this. CuPy has no read-only arrays.
        cos.flags.writeable = sin.flags.writeable = False
    return cos, sin


def _rotate_pairs(x, start_pos):
    """Rotate adjacent features through position-dependent angles."""
    if kernels.usable(x.data, allow_half=True):
        return ops.dispatch_amp("rotary", _rotary_impl, x, start_pos)
    return _rotary_composite(x, start_pos)


def _pair_angles(x, start_pos, dtype):
    xp = backend.get_array_module(x.data)
    length, dim = x.shape[-2:]
    if dim % 2:
        raise ValueError(f"RoPE requires an even head dimension, got {dim}")

    return _rotary_angles(xp, backend._device_id(xp), start_pos, length, dim, dtype)


def _rotary_impl(x, start_pos):
    xp = backend.get_array_module(x.data)
    dtype = xp.float32 if x.dtype == xp.float16 else x.dtype
    cos, sin = _pair_angles(x, start_pos, dtype)
    out = Tensor._from_result(kernels.rotary(x.data, cos, sin))
    out.is_leaf = False
    out.grad_fn = "rotary"

    def _backward(grad):
        x._accumulate_grad(kernels.rotary(grad, cos, sin, inverse=True))

    return ops._record_fusion(out, _backward, lambda value: _rotary_composite(value, start_pos), x)


def _rotary_composite(x, start_pos):
    cos, sin = _pair_angles(x, start_pos, x.dtype)

    # Real and imaginary parts of (even + i * odd) * exp(i * angle).
    even, odd = x[..., ::2], x[..., 1::2]
    pairs = ops.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1)
    return pairs.reshape(x.shape)


def apply_rope(Q, K, start_pos: int = 0):
    """Rotate Q and K of shape (B, H, length, d), preserving their shapes.

    Each pair r rotates by p * 10000**(-2r/d) at position p. Both sequences
    start at integer start_pos (default 0). An odd d raises ValueError.
    With GPU fusion each input activation hook sees its rotated result once.
    """
    return _rotate_pairs(Q, start_pos), _rotate_pairs(K, start_pos)


def _alibi_bias(Q, K, start_pos):
    xp = backend.get_array_module(Q.data, K.data)
    heads, length = Q.shape[1:3]
    # Extra heads take the odd exponents from the next power of two.
    n = 1 << (heads.bit_length() - 1)
    slopes = [2 ** (-8 * i / n) for i in range(1, n + 1)]
    slopes.extend(2 ** (-8 * (i + 0.5) / n) for i in range(heads - n))
    slopes = xp.asarray(slopes, dtype=Q.dtype)
    queries = xp.arange(start_pos, start_pos + length)
    distance = xp.abs(queries[:, None] - xp.arange(K.shape[2])).astype(Q.dtype)
    return -slopes[None, :, None, None] * distance


def get_alibi_bias(Q, K):
    """Return ALiBi scores -slope[h] * |i - j| of shape (1, H, T, S).

    Q and K are tensors of shape (B, H, T, d) and (B, H, S, d).
    Both position sequences begin at zero.
    """
    return _alibi_bias(Q, K, 0)


def get_relative_position_index(win_h: int, win_w: int):
    """Map all pairs in an integer win_h by win_w window to offset indices.

    Return an (N, N) array for N = win_h * win_w, in row-major order.
    """
    xp = backend.xp
    # win_h * win_w relative coordinates
    coords_h = xp.arange(win_h)
    coords_w = xp.arange(win_w)
    coords = xp.stack(xp.meshgrid(coords_h, coords_w, indexing='ij'))  # 2, Wh, Ww
    coords_flatten = coords.reshape(2, -1)  # 2, Wh*Ww
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
    relative_coords = relative_coords.transpose(1, 2, 0)  # Wh*Ww, Wh*Ww, 2
    relative_coords[:, :, 0] += win_h - 1
    relative_coords[:, :, 1] += win_w - 1
    relative_coords[:, :, 0] *= 2 * win_w - 1
    return relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
