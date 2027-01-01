from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Callable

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
        self.loss_scaled = False
        # Keep each model alive until update_scale() so its id cannot be reused.
        self.unscaled: dict[int, tuple[Any, bool]] = {}
        self.stepped: set[int] = set()

    @property
    def scaler(self) -> DynamicLossScaler:
        """Create the loss scaler on first use with the current initial scale."""
        if self._scaler is None:
            self._scaler = DynamicLossScaler(init_scale=backend.SCALING_FACTOR)
        return self._scaler

    # Default op policy
    FP16_SAFE = {
        "abs", "neg", "tanh", "relu", "clip",
        "rotary", "gelu", "swish", "swiglu",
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
        "exp", "log", "sin", "cos", "sqrt", "erf", "erfc",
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
        "cross_entropy", "nll_loss", "binary_cross_entropy", "dice",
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
        None. The outermost forward pass controls whether to start scaling.
        Once started, scaling continues until `update_scale()`.

    Notes:
        AMP pays off on GPUs with Tensor Cores (Volta, compute capability 7.0,
        and newer) when large matrix products dominate the step. Prefer sizes
        divisible by 8. On Pascal (e.g. GTX 1060) half precision is slower.
        In small models the extra casts and loss scaling, launched one by one
        from Python, cost more than the faster products save.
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

def dispatch_amp(opname: str, fn: Callable, *args, **kwargs):
    """Run an operation under the current AMP policy.

    Args:
        opname (str): Policy key. Unknown operations use the master dtype.
        fn (Callable): Implementation receiving the converted operands.
        *args: Positional operands, including lists and tuples of tensors.
        **kwargs: Options passed through to the implementation.

    Returns:
        The result of `fn`. Floating reductions and losses in `REDUCE_FP32`
        keep the master dtype (float32 by default) even for float16 inputs.
        Integer results retain their dtype.
    """
    if not STATE.enabled or not STATE.available:
        return fn(*args, **kwargs)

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
            # A half loss would round d(S * loss)/d(loss) = 65536 to infinity.
            return fn(*cargs, **kwargs)
    return fn(*cargs, **kwargs)

def scale_loss(loss):
    """Scale a loss before backward, using one scale for all accumulated gradients.

    Args:
        loss (Tensor): Scalar floating-point loss.

    Returns:
        Tensor: The loss multiplied by S if AMP is active or scaling has
        already started since the last update. Otherwise, the original loss.

    Notes:
        Scaling protects small float16 gradients from rounding to zero. It is
        a cost of AMP, not a speedup: see `autocast` for when AMP is faster.
    """
    if not STATE.active and not STATE.loss_scaled:
        return loss
    scaled = STATE.scaler.scale_loss(loss)
    STATE.loss_scaled = True
    return scaled

def unscale(grad):
    """Divide a gradient of a scaled loss by S so that a loss can use its true value.

    The derivative of S * L is S * dL/dx. A penalty such as mean(||g||**2) would
    otherwise contain S**2, and scaling the final loss would multiply it by S again.
    The division is recorded in the graph, so the penalty can be differentiated.
    Unlike `unscale_grads`, which divides `Parameter.grad` in place before the
    optimizer step, this function leaves all gradients of the model unchanged.

    Args:
        grad (Tensor): Gradient of any shape from `autograd.grad` on a scaled loss.

    Returns:
        Tensor: grad / S of the same shape in the master dtype (float32 by default),
        converted before the division, because small float16 values would round to
        zero. If no loss was scaled since `update_scale()`, `grad` itself.

    Notes:
        Call it before `update_scale()`, which may change S. A NaN or infinity
        in `grad` blocks every pending model step using this scale, even when
        the penalty is independent of the trainable parameters. Completed
        steps stand. The check stays on the device until a step or scale check.

    Example:
        >>> from lunarlearn.amp import amp
        >>> from lunarlearn.core import autograd, ops
        >>> x.requires_grad = True
        >>> with amp.autocast():
        ...     loss = loss_fn(model(x), y)
        >>> g, = autograd.grad(amp.scale_loss(loss), x, create_graph=True)
        >>> g = amp.unscale(g)                          # dL/dx without S
        >>> penalty = ops.mean(ops.sum(g * g, axis=1))  # mean(||g||**2)
        >>> amp.scale_loss(loss + 0.1 * penalty).backward()
        >>> amp.step_if_ready(optimizer, model)
        >>> amp.update_scale()
    """
    if not STATE.loss_scaled:
        return grad
    with _suspend_casting():
        master = grad.to(dtype=backend.DTYPE)
        STATE.scaler._record_penalty(master.data)
        return master / STATE.scaler.scale

def unscale_grads(model):
    """Unscale a model's gradients once before optional clipping.

    Call this after the final `backward()` for this model. A later scaled
    `backward()` would add gradients multiplied by the loss scale S to the
    already unscaled gradients.

    Args:
        model (Module): Model whose parameters hold the accumulated gradients.

    Returns:
        bool: Whether to take the optimizer step. The result is reused by
        `step_if_ready`. Non-finite trainable gradients block this model only.
        A non-finite gradient in `unscale` blocks all pending models until
        `update_scale()`. In both cases return False and leave gradients unchanged.

    Raises:
        RuntimeError: If this model was already unscaled in the current scaled step.
    """
    if not STATE.loss_scaled:
        return True
    key = id(model)
    if key in STATE.unscaled:
        raise RuntimeError(
            "Gradients for this model were already unscaled. "
            "Call amp.update_scale() after all models finish the step."
        )
    ready = STATE.scaler.unscale_grads(model)
    STATE.unscaled[key] = model, ready
    return ready

def step_if_ready(optimizer, model):
    """Unscale if necessary and update the model only for a safe step.

    A non-finite gradient in `unscale` blocks all remaining steps until
    `update_scale()`, even for a model already checked by `unscale_grads`.
    It does not roll back completed steps.

    Args:
        optimizer (BaseOptimizer): Optimizer receiving the model's parameter descriptors.
        model (Module): Model used for the backward pass.

    Raises:
        RuntimeError: If a scaled step was already attempted for this model
            since the last `update_scale()`, even if it was skipped.
    """
    if STATE.loss_scaled:
        key = id(model)
        if key in STATE.stepped:
            raise RuntimeError(
                "step_if_ready() was already called for this model. "
                "Call amp.update_scale() after all models finish the step."
            )
        if key in STATE.unscaled:
            _, ready = STATE.unscaled[key]
            # A penalty may have been evaluated after clipping this model.
            ready = ready and STATE.scaler._check_finite()
        else:
            ready = unscale_grads(model)
        STATE.stepped.add(key)
        if not ready:
            return
    optimizer.step(model.parameters(with_layer=True))

def update_scale():
    """Update the shared scale once after all models have attempted their steps.

    Call `scale_loss(loss).backward()` for each loss, optionally call
    `unscale_grads(model)` before clipping, then call `step_if_ready` per
    model and `update_scale()` once. Call `update_scale()` even if the
    iteration is interrupted. This ends loss scaling for the iteration and
    releases all model references, including those for skipped steps. A NaN
    or infinity in any `unscale` call reduces the scale once, even without
    a model check, and the block on pending steps ends here. Otherwise, if
    no model was checked, the scale and growth counter stay unchanged.
    """
    if STATE.loss_scaled:
        STATE.scaler.update()
        STATE.loss_scaled = False
        STATE.unscaled.clear()
        STATE.stepped.clear()
