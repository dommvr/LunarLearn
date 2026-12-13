from math import prod

import lunarlearn.core.backend.backend as backend


def calculate_fan_in_and_fan_out(shape):
    """
    Compute fan_in and fan_out for weights laid out as (out, in, *kernel).

    Args:
        shape (tuple[int, ...]): Output width, input width, and optional kernel dimensions.

    Returns:
        tuple[int, int]: Input and output widths multiplied by the number of
            elements in each kernel. Shapes with fewer than two axes use (1, 1).
    """
    if len(shape) < 2:
        return 1, 1
    receptive_field_size = prod(shape[2:])
    return shape[1] * receptive_field_size, shape[0] * receptive_field_size

def He(shape, uniform=False):
    """
    Sample zero-mean He weights with variance 2 / fan_in.

    Args:
        shape (tuple[int, ...]): Weight shape in (out, in, *kernel) layout.
        uniform (bool): Sample uniformly instead of normally. Defaults to False.

    Returns:
        ndarray: Weights of the requested shape and backend dtype.
    """
    xp = backend.xp
    fan_in, _ = calculate_fan_in_and_fan_out(shape)
    if uniform:
        limit = xp.sqrt(6.0 / fan_in, dtype=backend.DTYPE)
        return xp.random.uniform(-limit, limit, shape).astype(backend.DTYPE)
    else:
        return xp.random.randn(*shape).astype(backend.DTYPE) * xp.sqrt(2.0 / fan_in, dtype=backend.DTYPE)

def Xavier(shape, uniform=True):
    """
    Sample zero-mean Xavier weights with variance 2 / (fan_in + fan_out).

    Args:
        shape (tuple[int, ...]): Weight shape in (out, in, *kernel) layout.
        uniform (bool): Sample uniformly instead of normally. Defaults to True.

    Returns:
        ndarray: Weights of the requested shape and backend dtype.
    """
    xp = backend.xp
    fan_in, fan_out = calculate_fan_in_and_fan_out(shape)
    if uniform:
        limit = xp.sqrt(6.0 / (fan_in + fan_out), dtype=backend.DTYPE)
        return xp.random.uniform(-limit, limit, shape).astype(backend.DTYPE)
    else:
        return xp.random.randn(*shape).astype(backend.DTYPE) * xp.sqrt(2.0 / (fan_in + fan_out), dtype=backend.DTYPE)

def LeCun(shape, uniform=False):
    """
    Sample zero-mean LeCun weights with variance 1 / fan_in.

    Args:
        shape (tuple[int, ...]): Weight shape in (out, in, *kernel) layout.
        uniform (bool): Sample uniformly instead of normally. Defaults to False.

    Returns:
        ndarray: Weights of the requested shape and backend dtype.
    """
    xp = backend.xp
    fan_in, _ = calculate_fan_in_and_fan_out(shape)
    if uniform:
        limit = xp.sqrt(3.0 / fan_in, dtype=backend.DTYPE)
        return xp.random.uniform(-limit, limit, shape).astype(backend.DTYPE)
    else:
        return xp.random.randn(*shape).astype(backend.DTYPE) * xp.sqrt(1.0 / fan_in, dtype=backend.DTYPE)

def Orthogonal(shape, gain=1.0):
    """
    Sample a matrix with orthonormal columns if tall or square and rows if wide.
    Dimensions after the first axis are flattened for QR and restored afterward.

    Args:
        shape (tuple[int, ...]): Weight shape with at least two axes.
        gain (float): Weight multiplier. Defaults to 1.0, suitable for tanh.
            A common value for ReLU is sqrt(2). Scaling preserves the weight dtype.

    Returns:
        ndarray: Scaled orthogonal weights of the requested shape and backend dtype.

    Raises:
        ValueError: If the shape has fewer than two axes.
    """
    xp = backend.xp
    if len(shape) < 2:
        raise ValueError("Orthogonal initializer requires at least 2D shape")

    flat_shape = (shape[0], prod(shape[1:]))
    a = xp.random.randn(*flat_shape).astype(backend.DTYPE)

    # Reduced QR gives orthonormal columns, so factor a wide matrix's transpose.
    wide = flat_shape[0] < flat_shape[1]
    if wide:
        a = a.T
    q, r = xp.linalg.qr(a)
    q = q.astype(backend.DTYPE)

    # Choose the column signs so the implied R has a nonnegative diagonal.
    q *= xp.where(xp.diag(r) < 0, -1, 1)
    if wide:
        q = q.T

    return q.reshape(shape) * float(gain)

INITIALIZATION = {
    "he": He,
    "xavier": Xavier,
    "lecun": LeCun,
    "orthogonal": Orthogonal
}

ALIASES = {
    "he_normal": lambda shape: He(shape, uniform=False),
    "he_uniform": lambda shape: He(shape, uniform=True),
    "xavier_normal": lambda shape: Xavier(shape, uniform=False),
    "xavier_uniform": lambda shape: Xavier(shape, uniform=True),
    "lecun_normal": lambda shape: LeCun(shape, uniform=False),
    "lecun_uniform": lambda shape: LeCun(shape, uniform=True),
}

ALL_INITIALIZATIONS = {**INITIALIZATION, **ALIASES}

AUTO_INIT_MAP = {
    "none": "xavier",
    "linear": "xavier",
    "sigmoid": "xavier",
    "relu": "he",
    "relu6": "he",
    "leaky_relu": "he",
    "tanh": "xavier",
    "softmax": "xavier",
    "log_softmax": "xavier",
    "swish": "he",
    "mish": "he",
    "gelu": "he",
    "softplus": "xavier",
    "elu": "he",
    "selu": "lecun",
}

def get_initialization(name_or_fn, activation: str = None):
    """
    Resolve a weight initializer by case-insensitive name or return a callable as given.

    Args:
        name_or_fn (str or callable): Initializer name, alias, "auto", or a callable.
        activation (str or None): Activation for "auto". Defaults to None, which
            selects Xavier initialization as for a linear activation.

    Returns:
        callable: The selected weight initializer.

    Raises:
        TypeError: If name_or_fn is neither a string nor callable.
        ValueError: If the initializer or automatic activation name is unknown.
    """
    if callable(name_or_fn):
        return name_or_fn

    if isinstance(name_or_fn, str):
        name_or_fn = name_or_fn.lower()

        if name_or_fn == "auto":
            act = "none" if activation is None else activation.lower()
            if act not in AUTO_INIT_MAP:
                raise ValueError(
                    f"No automatic initializer mapping found for activation '{activation}'. "
                    f"Supported activations: {list(AUTO_INIT_MAP.keys())}"
                )
            name_or_fn = AUTO_INIT_MAP[act]

        if name_or_fn not in ALL_INITIALIZATIONS:
            raise ValueError(
                f"Unsupported weight initialization '{name_or_fn}'. "
                f"Available: {list(INITIALIZATION.keys())}, "
                f"Aliases: {list(ALIASES.keys())}, "
                f"'auto'"
            )
        return ALL_INITIALIZATIONS[name_or_fn]

    raise TypeError("Weight initialization must be a string or a callable")

def initialize_weights(w_shape, b_shape, w_init, activation, uniform=False, gain=1.0, zero_bias=False, bias_value=None, bias=True):
    """
    Initialize weights and biases based on chosen scheme and activation.

    Args:
        w_shape (tuple): Weight shape in (out, in, *kernel) layout.
        b_shape (tuple): Shape of the biases.
        w_init (str or callable): Initializer name, "auto", or a function taking w_shape.
        activation (str or None): Activation used for automatic initialization and bias.
        uniform (bool): Select the uniform distribution for He, Xavier or LeCun,
            including when selected by "auto". Defaults to False. Aliases select
            their named distribution.
        gain (float): Weight multiplier for every initializer. Scaling preserves
            the dtype of floating-point weights. Defaults to 1.0.
        zero_bias (bool): Use zero for the default bias with any activation. Defaults to False.
        bias_value (float or None): Explicit bias value, overriding the activation-based
            default. Defaults to None.
        bias (bool): Whether to allocate a bias array. Defaults to True.

    Returns:
        tuple[ndarray, ndarray or None]: Weights and, if enabled, biases with the given shapes.

    Raises:
        TypeError: If w_init is neither a string nor callable.
        ValueError: If the initializer or automatic activation name is unknown, or the
            selected initializer rejects the shape.
    """
    xp = backend.xp
    init_fn = get_initialization(w_init, activation)

    if init_fn is He or init_fn is Xavier or init_fn is LeCun:
        W = init_fn(w_shape, uniform=uniform)
    else:
        W = init_fn(w_shape)
    if gain != 1.0:
        W = W * float(gain)

    if bias:
        if bias_value is not None:
            b = xp.full(b_shape, bias_value, dtype=backend.DTYPE)
        # Initialize biases depending on activation
        elif not zero_bias and activation in {"relu", "leaky_relu", "elu"}:
            # Small positive bias helps ReLU family avoid dead neurons
            b = xp.full(b_shape, 0.01, dtype=backend.DTYPE)
        else:
            # Safe default: zeros
            b = xp.zeros(b_shape, dtype=backend.DTYPE)
    else:
        b = None

    return W, b
