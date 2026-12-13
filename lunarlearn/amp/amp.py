from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Callable
from weakref import ref

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.amp.loss_scaler import DynamicLossScaler


class _AmpState:
    @property
    def available(self) -> bool:
        return backend.MIXED_PRECISION and backend.gpu_available()
    
    enabled: bool = False
    active: bool = False
    compute_dtype = None

    def __init__(self):
        self._scaler = None
        self.depth = 0
        self.loss_index = 0
        self.unscaled = {}

    @property
    def scaler(self) -> DynamicLossScaler:
        """Create the loss scaler on first use with the current initial scale."""
        if self._scaler is None:
            self._scaler = DynamicLossScaler(init_scale=backend.SCALING_FACTOR)
        return self._scaler

    # Default op policy
    FP16_SAFE = {
        "abs", "neg", "tanh", "relu", "nll_loss", "clip",
        "add", "subtract", "multiply", "maximum",
        "minimum", "where",
        "matmul", "dot", "einsum",
        "transpose", "reshape", "squeeze", "unsqueeze",
        "concatenate", "stack", "split", "slice", "flatten",
        "flip", "roll", "gather", "scatter",
        "expand", "repeat", "tile", "pad",
        "im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather",
        "dropout", "upsample", "avg_pool2d", "sort", "cumsum",
        "multinomial", "searchsorted", "bbox_iou"
    }
    FP32_FORCE = {
        "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
        "arange", "eye", "random_normal", "random_uniform",
        "exp", "log", "sqrt", "erf", "erfc",
        "divide", "power",
        "eq", "ne", "lt", "le", "gt", "ge",
        "logical_add", "logical_or", "logical_xor",
        "logical_not",
        "max", "min", "argmax", "argmin",
        "inv", "det", "trace", "svd",
        "normalize", "normalize_absmax", "renorm"
    }
    REDUCE_FP32 = {
        "sum", "mean", "var", "std", "logsumexp", "norm",
        "sigmoid", "softmax", "log_softmax", "log_sigmoid",
        "cross_entropy", "binary_cross_entropy", "dice",
        "cosine_similarity", "binary_cross_entropy_with_logits",
        "binary_cross_entropy_dice", "focal", "huber", "kl_divergence",
        "mean_absolute_error", "mean_squared_error", "triplet", "iou_loss",
        "solve"
    }

STATE = _AmpState()

def is_available() -> bool:
    """Return whether mixed precision is enabled and CuPy can access a GPU."""
    return STATE.available

@contextmanager
def autocast(enabled: bool = True, dtype: Any | None = None):
    """Select the casting policy for a forward pass, restoring nested settings on exit.

    Args:
        enabled (bool): Enable casting when AMP is available. Defaults to True.
        dtype (dtype, optional): Override the compute dtype of FP16-safe operations.
            Defaults to the outer policy or the backend compute dtype.

    Yields:
        None. After the outermost forward pass, loss scaling uses its AMP setting.
    """
    previous = STATE.enabled, STATE.active, STATE.compute_dtype
    use_amp = bool(enabled) and STATE.available
    STATE.depth += 1
    STATE.enabled = STATE.active = use_amp
    if dtype is not None:
        STATE.compute_dtype = dtype
    try:
        yield
    finally:
        STATE.depth -= 1
        STATE.enabled, STATE.active, STATE.compute_dtype = previous
    if STATE.depth == 0:
        STATE.active = use_amp

@contextmanager
def _suspend_casting():
    """Keep the caller's precision for internal operations without changing loss scaling."""
    enabled = STATE.enabled
    STATE.enabled = False
    try:
        yield
    finally:
        STATE.enabled = enabled

def _promote_dtype(args):
    # Only floating inputs participate. A mask alone uses the default mean dtype.
    dtype = backend.DTYPE
    for arg in args:
        if isinstance(arg, Tensor) and arg.dtype.kind == "f":
            if arg.dtype != backend.C_DTYPE:
                return backend.DTYPE
            dtype = backend.C_DTYPE
    return dtype

def _cast_arg_to(a: Any, dtype, casts) -> Any:
    if not isinstance(a, Tensor) or a.dtype.kind != "f" or a.dtype == dtype:
        return a
    # Reuse the same graph node for repeated inputs so the operation sees one
    # hook source. Gradient hooks stay on the original tensor, upstream of astype.
    if a not in casts:
        cast = a.astype(dtype, copy=False)
        cast._activation_hooks = a._activation_hooks.copy()
        casts[a] = cast
    return casts[a]

def _walk_and_cast(args, dtype, casts):
    if isinstance(args, (list, tuple)):
        return type(args)(_walk_and_cast(x, dtype, casts) for x in args)
    return _cast_arg_to(args, dtype, casts)

def _want_fp32(opname: str) -> bool:
    return (opname in STATE.FP32_FORCE) or (opname in STATE.REDUCE_FP32)

def _want_fp16(opname: str) -> bool:
    return opname in STATE.FP16_SAFE

def _maybe_promote_output(opname: str, out: Tensor, in_dtype=None) -> Tensor:
    """
    For reduce_fp32 ops: compute in fp32 but cast back to input dtype if safe.

    Args:
        opname (str): Name of the op.
        out (Tensor): Output tensor after computation.
        in_dtype (dtype): Original input dtype before promotion.
    """
    if (opname in STATE.REDUCE_FP32 and isinstance(out, Tensor)
            and out.dtype.kind == "f" and out.dtype != in_dtype):
        return out.astype(in_dtype, copy=False)
    return out

def dispatch_amp(opname: str, fn: Callable, *args, **kwargs):
    """Run an operation under the current AMP policy.

    Args:
        opname (str): Policy key. Unknown operations use the master dtype.
        fn (Callable): Implementation receiving the converted operands.
        *args: Positional operands, including lists and tuples of tensors.
        **kwargs: Options passed through to the implementation.

    Returns:
        The result of `fn`. Floating reductions on half inputs return to half
        precision after computing in the master dtype.
    """
    if not STATE.enabled or not STATE.available:
        return fn(*args, **kwargs)

    in_dtype = _promote_dtype(args)

    # Decide compute dtype
    if _want_fp32(opname):
        compute_dtype = backend.DTYPE
    elif _want_fp16(opname):
        compute_dtype = backend.C_DTYPE if STATE.compute_dtype is None else STATE.compute_dtype
    else:
        # Unknown op -> conservative default: fp32
        compute_dtype = backend.DTYPE

    cargs = _walk_and_cast(args, compute_dtype, {})
    if compute_dtype == backend.DTYPE:
        # A composite such as var must also square its deviations in full precision.
        with _suspend_casting():
            out = fn(*cargs, **kwargs)
    else:
        out = fn(*cargs, **kwargs)
    return _maybe_promote_output(opname, out, in_dtype)

def scale_loss(loss):
    """Return the scalar loss tensor multiplied by the current scale if AMP is active."""
    if not STATE.active:
        return loss
    STATE.loss_index += 1
    return STATE.scaler.scale_loss(loss)

def unscale_grads(model):
    """Unscale a model's gradients once before optional clipping.

    Args:
        model (Module): Model whose parameters hold the accumulated gradients.

    Returns:
        bool: Whether to take the optimizer step. The result is reused by
        `step_if_ready`, including when non-finite gradients require skipping it.
    """
    if not STATE.active:
        return True
    key = id(model)
    if key in STATE.unscaled:
        # Clipping can replace the arrays. Only a new loss can start another step.
        index, previous, ready = STATE.unscaled[key]
        if index == STATE.loss_index:
            return ready
        # Another model may have scaled its loss. Backward on this model
        # replaces its gradients, even when accumulating into an existing leaf.
        grads = tuple(STATE.scaler._iter_grads(model))
        if len(previous) == len(grads) and all(
            old() is grad for old, grad in zip(previous, grads, strict=True)
        ):
            return ready
    ready = STATE.scaler.unscale_grads(model)
    # Do not keep discarded gradients or the model alive after a skipped step.
    previous = tuple(ref(grad) for grad in STATE.scaler._iter_grads(model))
    STATE.unscaled[key] = STATE.loss_index, previous, ready
    return ready

def step_if_ready(optimizer, model):
    """Unscale if necessary and update the model only for a safe step.

    Args:
        optimizer (BaseOptimizer): Optimizer receiving the model's parameter descriptors.
        model (Module): Model used for the backward pass.
    """
    if id(model) in STATE.unscaled:
        ready = unscale_grads(model)
        del STATE.unscaled[id(model)]
    else:
        ready = not STATE.active or STATE.scaler.unscale_grads(model)
    if ready:
        optimizer.step(model.parameters(with_layer=True))
