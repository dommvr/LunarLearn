"""Scoped NF4 simulation for parameter compute copies."""

from contextlib import contextmanager

from lunarlearn.core.tensor.ops import _suppress_activation_hooks
from lunarlearn.core.tensor.parameter import _transform_compute
from lunarlearn.quantization.utils import _check_block_size, _nf4_weight


def _nf4_transform(block_size):
    """Return the map from a compute copy to its NF4 simulation."""
    def transform(weight):
        # Hooks belong to the layer operation consuming this copy.
        with _suppress_activation_hooks():
            return _nf4_weight(weight, block_size)

    return transform


@contextmanager
def quantization_autocast(bits: int = 4, block_size: int = 64, enabled: bool = True):
    """Simulate NF4 on Parameter.to_compute() results inside this scope.

    Each floating weight retains its shape and dtype. Its backward uses the
    identity STE. Master weights and layer activations stay unchanged.
    Only bits=4 is supported. For affine 8-bit simulation with explicit
    scale and zero point use fake_quantize_8bit directly. A checkpoint segment
    recomputes with the setting of its forward, wherever backward() is called.

    Args:
        bits (int): Weight code width (default 4).
        block_size (int): Values per scale (default 64).
        enabled (bool): False suspends even an enclosing scope (default True).

    Raises:
        ValueError: For unsupported bits or invalid block_size when enabled.
    """
    if enabled:
        if bits != 4:
            raise ValueError(f"Only bits=4 is supported for NF4 weights, got {bits}")
        _check_block_size(block_size)
    with _transform_compute(_nf4_transform(block_size) if enabled else None):
        yield
