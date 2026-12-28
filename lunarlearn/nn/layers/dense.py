from numbers import Integral, Real

from lunarlearn.nn.activations.activations import get_activation
from lunarlearn.nn.initializations.initializations import get_initialization, initialize_weights
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class Dense(BaseLayer):
    """
    Fully connected (dense) layer with lazy initialization and autograd support.

    Maps inputs of shape `(*, n_in)` to `(*, nodes)`, preserving all leading
    axes. The affine map is `A_prev @ W.T + b` by default, followed by
    activation and, during training, dropout if `keep_prob < 1`.

    Parameters
    ----------
    nodes : int
        Number of output units (neurons).
    activation : str, callable or None, default='linear'
        A name from `lunarlearn.nn.activations.ACTIVATIONS`, a function taking
        a Tensor, or None for a linear activation.
    w_init : str or callable, default='auto'
        Initializer name, alias, or function taking the shape (nodes, n_in).
        'auto' selects the initializer for the named activation, or Xavier
        for None or a custom activation.
    uniform : bool, default=False
        If True, use uniform distribution in initialization (when supported).
    gain : numbers.Real, default=1
        Scaling factor applied during weight initialization.
    keep_prob : numbers.Real, default=1
        Probability of retaining an activation during training, in (0, 1].
        PyTorch's dropout probability is `p = 1 - keep_prob`.
    transpose_weight : bool, default=False
        If True, store W as (n_in, nodes) and compute `A_prev @ W`.
    bias : bool, default=True
        Whether to add a learnable bias per output unit.
    weight_norm : bool, default=False
        Whether to L2-normalize each output unit's weight vector before multiplication.

    Attributes
    ----------
    W : Parameter
        Weight matrix of shape (nodes, n_in), or (n_in, nodes) when
        transpose_weight is True. Initialized lazily.
    b : Parameter or None
        Bias of shape (1, nodes) when enabled.
    input_shape : tuple
        Input shape excluding the batch axis, recorded at initialization.
    output_shape : tuple
        Output shape excluding the batch axis, recorded at initialization.

    Raises
    ------
    ValueError
        If constructor options are invalid.
    """
    def __init__(self, nodes, activation='linear',
                 w_init='auto', uniform=False, gain=1, keep_prob=1, transpose_weight=False, bias=True, weight_norm=False):
        # Validate nodes
        if not isinstance(nodes, Integral) or nodes <= 0:
            raise ValueError(f"nodes must be a positive integer, got {nodes!r}")

        # Validate gain
        if not isinstance(gain, Real) or gain <= 0:
            raise ValueError(f"gain must be a positive real number, got {gain!r}")

        # Validate keep_prob
        if not isinstance(keep_prob, Real) or not (0 < keep_prob <= 1):
            raise ValueError(f"keep_prob must be a real number in the range (0, 1], got {keep_prob!r}")

        # Validate uniform
        if not isinstance(uniform, bool):
            raise ValueError("uniform must be True or False (boolean)")

        try:
            get_activation(activation)
            get_initialization(w_init, None if callable(activation) else activation)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

        super().__init__(trainable=True)
        self.nodes = int(nodes)
        self.activation = activation
        self.w_init = w_init
        self.uniform = uniform
        self.gain = float(gain)
        self.keep_prob = float(keep_prob)
        self.transpose_weight = transpose_weight
        self.bias = bias
        self.weight_norm = weight_norm

    def initialize(self, input_shape):
        """Allocate parameters for the input shape excluding the batch axis.

        Args:
            input_shape (tuple[int, ...]): Feature shape ending in n_in.

        Raises:
            ValueError: If input_shape is missing or has no feature axis.
        """
        if input_shape is None or len(input_shape) == 0:
            raise ValueError(f"input_shape must include a feature axis, got {input_shape!r}")

        input_shape = tuple(input_shape)
        n_in = input_shape[-1]
        W, b = initialize_weights(
            (self.nodes, n_in),
            (1, self.nodes),
            self.w_init,
            None if callable(self.activation) else self.activation,
            self.uniform,
            self.gain,
            bias=self.bias,
        )

        # Initialize in (out, in) layout so fan_in stays n_in in either layout.
        self.W = Parameter(W.T if self.transpose_weight else W, requires_grad=True)
        self.W.unit_axes = (1,) if self.transpose_weight else (0,)
        if b is not None:
            self.b = Parameter(b, requires_grad=True)
            self.b.unit_axes = ()
        else:
            self.b = None

        self._apply_param_settings()

        self.input_shape = input_shape
        self.output_shape = (*input_shape[:-1], self.nodes)

    def forward(self, A_prev: Tensor) -> Tensor:
        """
        Compute the forward pass of the dense (fully connected) layer.

        This method performs a linear transformation of the input, applies
        the specified activation function, and optionally applies dropout
        during training. Supports mixed precision.

        Args:
            A_prev (Tensor): Input of shape (*, n_in), with at least two axes.

        Returns:
            Tensor: Output of shape (*, nodes) after activation and any dropout.

        Raises:
            ValueError: If the input has fewer than two axes or its last
                dimension does not match the initialized weights.
        """
        if A_prev.ndim < 2:
            raise ValueError(f"Dense expects at least 2 input dimensions, got {A_prev.shape}")

        if self.W is None:
            self.initialize(A_prev.shape[1:])

        # Avoid importing the training package on the ordinary Dense path.
        branch_dropout = False
        if type(self.W) is not Parameter:
            from lunarlearn.train.finetuning.lora import LoRAParameter

            if isinstance(self.W, LoRAParameter) and self.W.keep_prob < 1:
                if self.weight_norm:
                    raise ValueError("LoRA with weight_norm requires keep_prob=1")
                branch_dropout = self.training

        if branch_dropout:
            Z = self.W.forward(A_prev)
        else:
            W = self.W.to_compute()
            if self.weight_norm:
                W = ops.l2_normalize(W, axis=0 if self.transpose_weight else 1)

            if self.transpose_weight:
                Z = ops.matmul(A_prev, W)
            else:
                Z = ops.matmul(A_prev, W.T)

        if self.b is not None:
            b = self.b.to_compute()
            Z += b

        # Activation
        activation = get_activation(self.activation)
        A = activation(Z)

        # Dropout (only during training)
        A = ops.dropout(A, self.keep_prob, training=self.training)

        return A
