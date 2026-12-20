import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class RNNCell(BaseLayer):
    """
    Vanilla Recurrent Neural Network (RNN) cell.

    Computes the hidden state update at a single timestep:
        h_t = activation(x_t @ Wxh + h_{t-1} @ Whh + bxh + bhh)

    Supports mixed precision and autograd, and is designed to be unrolled
    inside a `RecurrentBase`-derived layer (e.g., `RNN`, `GRU`, or `LSTM`).

    Args:
        hidden_size (int): Number of hidden units.
        activation (str, optional): Activation function to use (e.g. `"tanh"`, `"relu"`).
            Defaults to `"tanh"`.
        w_init (str, optional): Weight initialization method (e.g. `"xavier"`, `"he"`, `"auto"`).
            Defaults to `"auto"`.
        uniform (bool, optional): Whether to use uniform distribution for initialization.
            Defaults to False.
        gain (float, optional): Scaling gain for initialization. Defaults to 1.
        zero_bias (bool): Initialize ordinary biases to zero (default True).
        bias (bool): Include bias parameters (default True).

    Returns:
        Tensor: Hidden state at current timestep of shape `(batch, hidden_size)`.
    """
    def __init__(self, hidden_size, activation="tanh", w_init="auto", uniform=False, gain=1, zero_bias=True, bias=True):
        super().__init__(trainable=True)
        self.hidden_size = hidden_size
        self.activation = activation
        self.w_init = w_init
        self.uniform = uniform
        self.gain = gain
        self.zero_bias = zero_bias
        self.bias = bias

        self.Wxh = None
        self.Whh = None
        self.bxh = None
        self.bhh = None

    def initialize(self, input_shape):
        """Initialize parameters for one timestep with input_shape=(features,)."""
        from lunarlearn.nn.initializations.initializations import initialize_weights

        n_in = input_shape[-1]
        hs = self.hidden_size
        # Compute fan_in in (out, in) order, then store (in, out) for x_t @ W.

        Wxh, bxh = initialize_weights(
            (hs, n_in), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )
        Whh, bhh = initialize_weights(
            (hs, hs), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )

        self.Wxh = Parameter(Wxh.T, requires_grad=True)
        self.Whh = Parameter(Whh, requires_grad=True)
        self.Wxh.unit_axes = self.Whh.unit_axes = (1,)
        if self.bias:
            self.bxh = Parameter(bxh, requires_grad=True)
            self.bhh = Parameter(bhh, requires_grad=True)
            self.bxh.unit_axes = self.bhh.unit_axes = ()

        self._apply_param_settings()

        self.output_shape = (self.hidden_size,)

    def forward(self, x_t: Tensor, h_prev: Tensor) -> Tensor:
        """Update h of shape (batch, hidden_size) from x_t of shape (batch, features)."""
        if self.Wxh is None:
            self.initialize(x_t.shape[1:])

        weights = getattr(self, "_sequence_weights", None)
        if weights is None:
            weights = self._compute_weights()
        return self._step(x_t, h_prev, weights)

    def _compute_weights(self):
        xp = backend.xp

        Wxh = self.Wxh.to_compute()
        Whh = self.Whh.to_compute()
        if self.bias:
            bxh = self.bxh.to_compute()
            bhh = self.bhh.to_compute()
        else:
            z0 = xp.array(0, dtype=backend.DTYPE)
            bxh = bhh = z0

        return Wxh, Whh, bxh, bhh

    def _step(self, x_t, h_prev, weights):
        from lunarlearn.nn.activations.activations import get_activation

        Wxh, Whh, bxh, bhh = weights
        z = ops.matmul(x_t, Wxh) + ops.matmul(h_prev, Whh) + bxh + bhh

        activation = get_activation(self.activation)
        A = activation(z)

        return A