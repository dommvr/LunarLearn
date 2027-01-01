"""Scoped NF4 simulation for parameter compute copies."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from lunarlearn.core.tensor.ops import _suppress_activation_hooks
from lunarlearn.core.tensor.parameter import Parameter
from lunarlearn.quantization.utils import _check_block_size, _nf4_weight


_block_size = ContextVar("quantization_block_size", default=None)
_lock = Lock()
_active_scopes = 0


def _wrap_compute(original):
    def to_compute(parameter):
        weight = original(parameter)
        size = _block_size.get()
        if size is None:
            return weight
        # Hooks belong to the layer operation consuming this copy.
        with _suppress_activation_hooks():
            parameter.compute = _nf4_weight(weight, size)
        parameter._share_activation_hooks()
        return parameter.compute

    return to_compute


@contextmanager
def _block_size_disabled():
    token = _block_size.set(None)
    try:
        yield
    finally:
        _block_size.reset(token)


@contextmanager
def quantization_autocast(bits: int = 4, block_size: int = 64, enabled: bool = True):
    """Simulate NF4 on Parameter.to_compute() results inside this scope.

    Each floating weight retains its shape and dtype. Its backward uses the
    identity STE. Master weights and layer activations stay unchanged.
    Only bits=4 is supported. For affine 8-bit simulation with explicit
    scale and zero point use fake_quantize_8bit directly.

    Args:
        bits (int): Weight code width (default 4).
        block_size (int): Values per scale (default 64).
        enabled (bool): False suspends even an enclosing scope (default True).

    Raises:
        ValueError: For unsupported bits or invalid block_size when enabled.
    """
    global _active_scopes, _original_compute
    if not enabled:
        with _block_size_disabled():
            yield
        return
    if bits != 4:
        raise ValueError(f"Only bits=4 is supported for NF4 weights, got {bits}")
    _check_block_size(block_size)

    # Parameter has no global compute hook. Install one wrapper for overlapping
    # scopes, with a context-local setting so unrelated callers pass through.
    with _lock:
        if _active_scopes == 0:
            _original_compute = Parameter.to_compute
            Parameter.to_compute = _wrap_compute(_original_compute)
        _active_scopes += 1
    token = _block_size.set(block_size)
    try:
        yield
    finally:
        _block_size.reset(token)
        with _lock:
            _active_scopes -= 1
            if _active_scopes == 0:
                Parameter.to_compute = _original_compute
