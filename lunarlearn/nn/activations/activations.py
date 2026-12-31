import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import kernels
from lunarlearn.core.tensor.ops import _apply_activation_hooks, _suppress_activation_hooks


# -----------------------------
# Basic activations
# -----------------------------
def linear(x: Tensor, **kwargs) -> Tensor:
    """
    Linear activation (identity).

    Returns the input tensor unchanged.

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: The input tensor itself, preserving its autograd history.
    """
    return x

def sigmoid(x: Tensor, **kwargs) -> Tensor:
    """
    Sigmoid activation.

    Computes the elementwise sigmoid function: 1 / (1 + exp(-x)).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor with the input shape and values in [0, 1] at floating-point precision.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'sigmoid'`.
    """
    return ops.sigmoid(x)

def relu(x: Tensor, **kwargs) -> Tensor:
    """
    ReLU activation.

    Computes elementwise max(0, x).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Non-negative tensor with the input shape. The derivative at zero is zero.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'relu'`.
    """
    return ops.relu(x)

def leaky_relu(x: Tensor, alpha=0.01, **kwargs) -> Tensor:
    """
    Leaky ReLU activation.

    Computes elementwise x if x > 0 else alpha * x.

    Args:
        x (Tensor): Input tensor.
        alpha (float, optional): Slope for negative values. Default is 0.01.

    Returns:
        Tensor: Tensor with same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'leaky_relu'`.
        - Runs input activation hooks on the final result.
    """
    # Tensor multiplication puts a Python scalar on the input's device.
    alpha = float(alpha)
    with _suppress_activation_hooks():
        out = ops.where(x > 0, x, x * alpha)
    out.grad_fn = "leaky_relu"
    return _apply_activation_hooks(out, x)

def relu6(x: Tensor, **kwargs) -> Tensor:
    """
    Apply ReLU capped at six, min(max(x, 0), 6), elementwise.

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor with the input shape and values in [0, 6].
            The input derivative is one inside (0, 6) and zero elsewhere.

    Notes:
        - Sets `Tensor.grad_fn = 'relu6'` before running input activation hooks.
    """
    with _suppress_activation_hooks():
        out = ops.clip(x, 0, 6)
    out.grad_fn = "relu6"
    return _apply_activation_hooks(out, x)

def tanh(x: Tensor, **kwargs) -> Tensor:
    """
    Tanh activation.

    Computes the elementwise hyperbolic tangent: (exp(x) - exp(-x)) / (exp(x) + exp(-x)).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor with values in (-1, 1).

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'tanh'`.
    """
    out = ops.tanh(x)
    return out

# -----------------------------
# Advanced activations
# -----------------------------
def softmax(x: Tensor, axis=-1, **kwargs) -> Tensor:
    """
    Softmax activation.

    Computes the softmax of the input tensor along the given axis.

    Args:
        x (Tensor): Input tensor.
        axis (int, optional): Axis along which to normalize. Default is -1.

    Returns:
        Tensor: Tensor with same shape as input and values summing to 1 along the specified axis.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'softmax'`.
    """
    return ops.softmax(x, axis=axis)

def log_softmax(x: Tensor, axis=-1, **kwargs) -> Tensor:
    """
    Log-Softmax activation.

    Computes log-softmax directly as x - log(sum(exp(x))) along the given axis
    using shifted logits for numerical stability.

    Args:
        x (Tensor): Input tensor.
        axis (int, optional): Axis along which to normalize. Default is -1.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'log_softmax'`.
    """
    return ops.log_softmax(x, axis=axis, epsilon=0)

def swish(x: Tensor, **kwargs) -> Tensor:
    """
    Swish activation.

    Computes x * sigmoid(x).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'swish'`.
        - Runs input activation hooks on the final result.
    """
    if isinstance(x, Tensor) and kernels.usable(x.data, allow_half=True):
        return ops.dispatch_amp("swish", _swish_impl, x, source=x)
    return _swish_composite(x, **kwargs)


def _swish_impl(x, *, source):
    half = x.dtype.name == "float16"
    out = Tensor._from_result(kernels.swish(x.data))
    out.is_leaf = False
    out.grad_fn = "swish"

    def _backward(grad):
        source._accumulate_grad(kernels.swish(source.data, grad))

    def replay(value):
        from lunarlearn.amp.amp import _suspend_casting

        # Match the fused backward's float32 product before rounding.
        if half:
            with _suspend_casting():
                return _swish_composite(value.to(dtype="float32"))
        return _swish_composite(value)

    return ops._record_fusion(out, _backward, replay, source)


def _swish_composite(x, **kwargs):
    with _suppress_activation_hooks():
        out = x * ops.sigmoid(x)
    out.grad_fn = "swish"
    return _apply_activation_hooks(out, x)

def mish(x: Tensor, **kwargs) -> Tensor:
    """
    Mish activation.

    Computes x * tanh(softplus(x)).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'mish'`.
        - Runs input activation hooks on the final result.
    """
    with _suppress_activation_hooks():
        out = x * ops.tanh(softplus(x))
    out.grad_fn = "mish"
    return _apply_activation_hooks(out, x)

def gelu(x: Tensor, approximate: bool = True, **kwargs) -> Tensor:
    """
    GELU activation.

    Computes the Gaussian Error Linear Unit as 0.5 * x * (1 + erf(x / sqrt(2))).
    The approximation replaces the erf term with tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)).

    Args:
        x (Tensor): Input tensor.
        approximate (bool, optional): Use approximate formula. Default is True.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'gelu'`.
        - Runs input activation hooks on the final result.
    """
    if isinstance(x, Tensor) and kernels.usable(x.data, allow_half=True):
        return ops.dispatch_amp("gelu", _gelu_impl, x, approximate, source=x)
    return _gelu_composite(x, approximate, **kwargs)


def _gelu_impl(x, approximate, *, source):
    # Capture only the precision so the temporary AMP cast can be released.
    half = x.dtype.name == "float16"
    out = Tensor._from_result(kernels.gelu(x.data, approximate))
    out.is_leaf = False
    out.grad_fn = "gelu"

    def _backward(grad):
        # Preserve a float32 parent's gradient instead of rounding it through
        # the half input cast. The forward output still follows the AMP policy.
        source._accumulate_grad(kernels.gelu(source.data, approximate, grad))

    def replay(value):
        from lunarlearn.amp.amp import _suspend_casting

        # Differentiating x**3 twice can send x**2 through a half cast
        # before multiplication by the saturated tanh derivative (0 * inf).
        if half:
            with _suspend_casting():
                return _gelu_composite(value.to(dtype="float32"), approximate)
        return _gelu_composite(value, approximate)

    return ops._record_fusion(out, _backward, replay, source)


def _gelu_composite(x, approximate=True, **kwargs):
    xp = backend.xp
    with _suppress_activation_hooks():
        if approximate:
            coeff = (2 / xp.pi) ** 0.5
            out = 0.5 * x * (1 + ops.tanh(coeff * (x + 0.044715 * (x ** 3))))
        else:
            out = 0.5 * x * (1 + ops.erf(x / (2 ** 0.5)))
    out.grad_fn = "gelu"
    return _apply_activation_hooks(out, x)

def softplus(x: Tensor, **kwargs) -> Tensor:
    """
    Softplus activation.

    Computes log(1 + exp(x)) elementwise via -log(sigmoid(-x)).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'softplus'`.
        - Runs input activation hooks on the final result.
    """
    with _suppress_activation_hooks():
        out = -ops.log_sigmoid(-x)
    out.grad_fn = "softplus"
    return _apply_activation_hooks(out, x)

def elu(x: Tensor, alpha=1.0, **kwargs) -> Tensor:
    """
    ELU activation.

    Computes x if x > 0 else alpha * (exp(x) - 1).

    Args:
        x (Tensor): Input tensor.
        alpha (float, optional): ELU parameter. Default is 1.0.

    Returns:
        Tensor: Tensor of same shape as input. The derivative at zero is alpha.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'elu'`.
    """
    return ops.elu(x, alpha=alpha)

def selu(x: Tensor, **kwargs) -> Tensor:
    """
    SELU activation.

    Computes scaled ELU: scale * (x if x>0 else alpha*(exp(x)-1)).

    Args:
        x (Tensor): Input tensor.

    Returns:
        Tensor: Tensor of same shape as input.

    Notes:
        - Fully compatible with autograd.
        - Sets `Tensor.grad_fn = 'selu'`.
        - Runs input activation hooks on the final result.
    """
    scale = 1.0507009873554805
    alpha = 1.6732632423543772
    with _suppress_activation_hooks():
        out = scale * ops.elu(x, alpha=alpha)
    out.grad_fn = "selu"
    return _apply_activation_hooks(out, x)

ACTIVATIONS = {
    "None": linear,
    "linear": linear,
    "sigmoid": sigmoid,
    "relu": relu,
    "leaky_relu": leaky_relu,
    "relu6": relu6,
    "tanh": tanh,
    "softmax": softmax,
    "log_softmax": log_softmax,
    "swish": swish,
    "mish": mish,
    "gelu": gelu,
    "softplus": softplus,
    "elu": elu,
    "selu": selu,
}

def get_activation(name_or_fn):
    """
    Fetch an activation function by name or return it directly if already callable.

    Args:
        name_or_fn (str or callable): 
            - If str, returns the corresponding activation function.
            - If callable, returns it directly (assumes correct signature).

    Returns:
        callable: The activation function.
    """
    if name_or_fn is None:
        name_or_fn = "None"
    if callable(name_or_fn):
        return name_or_fn
    if isinstance(name_or_fn, str):
        if name_or_fn not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{name_or_fn}'. "
                             f"Available: {list(ACTIVATIONS.keys())}")
        return ACTIVATIONS[name_or_fn]
    raise TypeError("Activation must be a string or a callable")
