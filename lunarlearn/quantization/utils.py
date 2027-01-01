"""Blockwise weight storage and straight-through estimators (STE) for training."""

import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops


# Unlike the asymmetric NF4 table in QLoRA, this symmetric table has no zero.
NF4_CODEBOOK = np.array([
    -1.0, -0.707569, -0.542209, -0.416819,
    -0.310905, -0.215946, -0.127341, -0.042095,
     0.042095,  0.127341,  0.215946,  0.310905,
     0.416819,  0.542209,  0.707569,  1.0
], dtype=np.float32)

NF4_QUANTILES = NF4_DEQUANTILES = NF4_CODEBOOK


def pack_4bit(indices):
    """Pack a flat array of N codes in [0, 15] into ceil(N/2) uint8 bytes.

    The first code occupies the high nibble. A missing low nibble is zero.
    """
    xp = backend.get_array_module(indices)
    indices = indices.astype(xp.uint8, copy=False)
    packed = indices[::2] << 4
    packed[:indices.size // 2] |= indices[1::2]
    return packed


def unpack_4bit(packed, original_numel: int):
    """Decode flat uint8 bytes, high nibble first, to original_numel int8 codes in [0, 15]."""
    xp = backend.get_array_module(packed)
    unpacked = xp.empty(len(packed) * 2, dtype=xp.int8)
    unpacked[::2] = packed >> 4
    unpacked[1::2] = packed & 0x0F
    return unpacked[:original_numel]


def quantize_fp8(scale: Tensor) -> Tensor:
    """Encode a floating tensor of any shape as same-shaped E4M3FN uint8 bytes.

    Round to nearest, ties to even. Unlike a torch.float8_e4m3fn cast, finite
    overflow saturates at ±448. Both infinities and NaNs encode as 0x7f.
    """
    xp = backend.get_array_module(scale.data)
    x = scale.data
    finite = xp.isfinite(x)
    magnitude = xp.where(finite, xp.minimum(xp.abs(x), 448.), 0.)
    # For 2**e <= x < 2**(e+1), one mantissa step is 2**(e-3).
    # Clamping e to -6 also gives the subnormal step 2**-9 at zero.
    _, exponent = xp.frexp(xp.maximum(magnitude, 2.**-6))
    e = exponent - 1
    units = xp.rint(xp.ldexp(magnitude, 3 - e)).astype(xp.int32)
    # Subtract the implicit leading 8 from (e + bias)*8 + units.
    # Addition carries rounded units == 16 into the next exponent.
    code = (e + 6) * 8 + units
    code = xp.where(xp.signbit(x), code | 0x80, code)
    return Tensor._from_result(xp.where(finite, code, 0x7F).astype(xp.uint8))


def dequantize_fp8(quantized: Tensor) -> Tensor:
    """Decode E4M3FN bytes of any shape to a same-shaped float32 tensor.

    For exponent field E and mantissa M, magnitude is (8+M)*2**(E-10)
    if E > 0 and M*2**-9 otherwise. Both 0x7f and 0xff represent NaN.
    """
    xp = backend.get_array_module(quantized.data)
    bits = quantized.data.astype(xp.uint8, copy=False)
    exponent = ((bits >> 3) & 15).astype(xp.int32)
    units = (bits & 7) + 8 * (exponent > 0)
    value = xp.ldexp(units.astype(xp.float32), xp.maximum(exponent, 1) - 10)
    signed = xp.where(bits & 0x80, -value, value)
    return Tensor._from_result(xp.where((bits & 0x7F) == 0x7F, xp.nan, signed), xp.float32)


def _check_block_size(block_size):
    if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size}")


def quantize_4bit(tensor: Tensor, block_size: int = 64) -> tuple[Tensor, Tensor, tuple]:
    """Encode N floating values in flat blocks of block_size (default 64).

    For each block choose the nearest symmetric NF4 level to x/max(abs(x)),
    breaking ties toward the lower index. A zero block decodes to zero.
    Only after level selection is the scale rounded to E4M3FN.

    Returns:
        Tuple of flat uint8 tensors (ceil(N/2) packed bytes and ceil(N/block_size)
        scale bytes) and the original shape. Storage is non-differentiable.

    Raises:
        ValueError: If block_size is not a positive integer.
    """
    _check_block_size(block_size)
    xp = backend.get_array_module(tensor.data)
    flat = tensor.data.ravel()
    width = min(block_size, flat.size or 1)
    padding = -flat.size % width
    if padding:
        flat = xp.pad(flat, (0, padding))
    blocks = flat.reshape(-1, width)
    scales = xp.max(xp.abs(blocks), axis=1)
    normalized = (blocks / xp.where(scales == 0, 1, scales)[:, None]).ravel()[:tensor.data.size]

    # Only the two neighbours can minimize distance. Avoid an N x 16 table
    # and keep all indices on the input device, even for the partial block.
    levels = xp.asarray(NF4_QUANTILES)
    upper = xp.searchsorted(levels, normalized).clip(1, 15)
    lower = upper - 1
    indices = xp.where(normalized - levels[lower] <= levels[upper] - normalized, lower, upper)
    packed = Tensor._from_result(pack_4bit(indices))
    return packed, quantize_fp8(Tensor._from_result(scales)), tensor.shape


def dequantize_4bit(packed: Tensor, scales: Tensor, block_size: int = 64, original_shape: tuple = None) -> Tensor:
    """Restore packed NF4 bytes and E4M3FN scale bytes to original_shape in float32.

    Flat value i equals level[code[i]] * scale[i // block_size] (default 64).
    Pass both flat uint8 tensors returned by quantize_4bit on the same device.
    Raises ValueError for a missing shape or a nonpositive/noninteger block size.
    """
    _check_block_size(block_size)
    if original_shape is None:
        raise ValueError("Pass original_shape from quantize_4bit to discard nibble padding.")
    xp = backend.get_array_module(packed.data, scales.data)
    numel = math.prod(original_shape)
    indices = unpack_4bit(packed.data, numel)
    values = xp.asarray(NF4_DEQUANTILES)[indices]
    decoded = dequantize_fp8(scales).data
    # Broadcast complete blocks without expanding one scale per element.
    end = numel - numel % block_size
    if end:
        values[:end].reshape(-1, block_size)[:] *= decoded[:end // block_size, None]
    if end < numel:
        values[end:] *= decoded[-1]
    return Tensor._from_result(values.reshape(original_shape))


def _nf4_weight(tensor, block_size):
    """Simulate storage even for inference weights, preserving the master graph."""
    packed, scales, shape = quantize_4bit(tensor, block_size)
    decoded = dequantize_4bit(packed, scales, block_size, shape)
    # The unary engine adds each STE contribution via tensor._accumulate_grad.
    return ops._unary_op(
        tensor, lambda x: decoded.data, lambda grad, x: grad, "fake_quantize_4bit",
        rules=(lambda g, y: g,),
    )


def fake_quantize_4bit(tensor: Tensor, block_size: int = 64) -> Tensor:
    """Simulate an NF4 round trip in blocks of block_size (default 64).

    Returns a tensor of the input shape and dtype with identity STE (dx = dy).
    With gradients disabled or a constant input, returns the input unchanged.
    Active quantization raises ValueError for a nonpositive/noninteger block size.
    """
    if not backend.is_grad_enabled() or not tensor.requires_grad:
        return tensor
    return _nf4_weight(tensor, block_size)


def fake_quantize_8bit(tensor: Tensor, scale: float, zero_point: float) -> Tensor:
    """Simulate unsigned per-tensor affine quantization of a floating tensor.

    Unlike PyTorch's integer zero point, a real offset is rounded first.
    With z = round(zero_point) and q = round(x/scale) + z (ties to even),
    return scale * (clip(q, 0, 255) - z) in the input shape and dtype.
    The STE adds dy to dx only where the unclipped q is in [0, 255].
    NaN stays NaN and receives no gradient, so an error in the input stays visible.
    PyTorch returns the lower limit of the range, -scale * z, instead.

    Raises:
        ValueError: If scale is not positive and finite or z is outside [0, 255].
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if not math.isfinite(zero_point) or not 0 <= round(zero_point) <= 255:
        raise ValueError(f"zero_point must round into [0, 255], got {zero_point}")
    xp = backend.get_array_module(tensor.data)
    z = round(zero_point)
    codes = xp.rint(tensor.data / scale) + z
    mask = (codes >= 0) & (codes <= 255)
    return ops._unary_op(
        tensor, lambda x: (xp.clip(codes, 0, 255) - z) * scale,
        lambda grad, x: grad * mask, "fake_quantize_8bit",
        rules=lambda a: (lambda g, y: g * Tensor(mask, dtype=a.dtype, device=a.device),),
    )
