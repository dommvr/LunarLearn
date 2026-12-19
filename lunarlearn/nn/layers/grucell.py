import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Parameter, ops



class GRUCell(BaseLayer):
    """
    Gated Recurrent Unit (GRU) cell.

    Computes the hidden state using gating mechanisms:
        z_t = sigmoid(x_t @ Wz + h_{t-1} @ Uz + bz_ih + bz_hh)
        r_t = sigmoid(x_t @ Wr + h_{t-1} @ Ur + br_ih + br_hh)
        h̃_t = activation(x_t @ Wh + (r_t * h_{t-1}) @ Uh + bh_ih + bh_hh)
        h_t = (1 - z_t) * h_{t-1} + z_t * h̃_t

    Reset precedes the recurrent projection and z weights the candidate.
    PyTorch instead uses r * (h @ Uh + b_hh) and weights the previous
    hidden state by z. The two conventions are not interchangeable.

    Args:
        hidden_size (int): Number of hidden units.
        activation (str, optional): Activation function for candidate state (`h̃_t`).
            Defaults to `"tanh"`.
        w_init (str, optional): Weight initialization strategy. Defaults to `"auto"`.
        uniform (bool, optional): Whether to sample weights from a uniform distribution.
            Defaults to False.
        gain (float, optional): Scaling gain for initialization. Defaults to 1.
        zero_bias (bool): Initialize ordinary biases to zero (default True).
        bias (bool): Include bias parameters (default True).

    Returns:
        Tensor: Updated hidden state `(batch, hidden_size)`.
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

    def initialize(self, input_shape):
        """Initialize parameters for one timestep with input_shape=(features,)."""
        from lunarlearn.nn.initializations.initializations import initialize_weights

        n_in = input_shape[-1]
        hs = self.hidden_size

        # Input weights + input biases (bias_ih)
        self.Wz, self.bz_ih = initialize_weights(
            (hs, n_in), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )
        self.Wr, self.br_ih = initialize_weights(
            (hs, n_in), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain, 
            zero_bias=self.zero_bias, bias=self.bias
        )
        self.Wh, self.bh_ih = initialize_weights(
            (hs, n_in), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )

        # Recurrent weights + recurrent biases (bias_hh)
        self.Uz, self.bz_hh = initialize_weights(
            (hs, hs), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )
        self.Ur, self.br_hh = initialize_weights(
            (hs, hs), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )
        self.Uh, self.bh_hh = initialize_weights(
            (hs, hs), (1, hs), self.w_init, self.activation,
            uniform=self.uniform, gain=self.gain,
            zero_bias=self.zero_bias, bias=self.bias
        )

        # Wrap parameters in Tensors (skip None biases when bias=False)
        for name in [
            "Wz", "Wr", "Wh",
            "Uz", "Ur", "Uh",
            "bz_ih", "br_ih", "bh_ih",
            "bz_hh", "br_hh", "bh_hh"
        ]:
            arr = getattr(self, name, None)
            if arr is not None:
                # Input matrices use (out, in) for fan_in and (in, out) for x_t @ W.
                if name.startswith("W"):
                    arr = arr.T
                param = Parameter(arr, requires_grad=True)
                if name.startswith(("W", "U")):
                    param.unit_axes = (1,)
                else:
                    param.unit_axes = ()
                setattr(self, name, param)

        self._apply_param_settings()
        self.output_shape = (hs,)

    def forward(self, x_t, h_prev):
        """Update h of shape (batch, hidden_size) from x_t of shape (batch, features)."""
        if getattr(self, "Wz", None) is None:
            self.initialize(x_t.shape[1:])

        weights = getattr(self, "_sequence_weights", None)
        if weights is None:
            weights = self._compute_weights()
        return self._step(x_t, h_prev, weights)

    def _compute_weights(self):
        xp = backend.xp
        Wz, Wr, Wh = self.Wz.to_compute(), self.Wr.to_compute(), self.Wh.to_compute()
        Uz, Ur, Uh = self.Uz.to_compute(), self.Ur.to_compute(), self.Uh.to_compute()

        if self.bias:
            bz_ih, br_ih, bh_ih = self.bz_ih.to_compute(), self.br_ih.to_compute(), self.bh_ih.to_compute()
            bz_hh, br_hh, bh_hh = self.bz_hh.to_compute(), self.br_hh.to_compute(), self.bh_hh.to_compute()
        else:
            z0 = xp.array(0, dtype=backend.DTYPE)
            bz_ih = br_ih = bh_ih = z0
            bz_hh = br_hh = bh_hh = z0

        return Wz, Wr, Wh, Uz, Ur, Uh, bz_ih, br_ih, bh_ih, bz_hh, br_hh, bh_hh

    def _step(self, x_t, h_prev, weights):
        from lunarlearn.nn.activations.activations import get_activation

        Wz, Wr, Wh, Uz, Ur, Uh, bz_ih, br_ih, bh_ih, bz_hh, br_hh, bh_hh = weights
        z_t = ops.sigmoid(ops.matmul(x_t, Wz) + bz_ih + ops.matmul(h_prev, Uz) + bz_hh)
        r_t = ops.sigmoid(ops.matmul(x_t, Wr) + br_ih + ops.matmul(h_prev, Ur) + br_hh)
        activation = get_activation(self.activation)
        h_tilde = activation(ops.matmul(x_t, Wh) + bh_ih + ops.matmul(r_t * h_prev, Uh) + bh_hh)

        h_t = (1 - z_t) * h_prev + z_t * h_tilde
        return h_t