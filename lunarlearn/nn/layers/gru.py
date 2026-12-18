from lunarlearn.nn.layers.recurrent_base import RecurrentBase
from lunarlearn.nn.layers.grucell import GRUCell

class GRU(RecurrentBase):
    """
    Gated Recurrent Unit (GRU) layer.

    Extends `RecurrentBase` to provide a full GRU implementation with:
        - Stateful hidden states across batches
        - Recurrent dropout between timesteps
        - Mixed precision and GPU compatibility
        - Autograd-friendly Tensor operations

    This layer unrolls a `GRUCell` over input timesteps, managing hidden state,
    dropout, and dtype consistency automatically. It supports both returning
    the full output sequence or only the last hidden state.

    Stateful batches must keep the same size until reset_state() is called.
    Saving or loading a state_dict leaves the running state untouched.

    Args:
        hidden_size (int): Number of hidden units in the GRU cell.
        return_sequences (bool, optional): If True, returns the full sequence of
            hidden states (shape: `(batch, timesteps, hidden_size)`).
            If False, returns only the last hidden state (shape: `(batch, hidden_size)`).
            Defaults to False.
        activation (str, optional): Activation function used in candidate hidden state.
            Typically `"tanh"`. Defaults to `"tanh"`.
        w_init (str, optional): Weight initialization strategy (e.g. `"xavier"`, `"he"`, `"uniform"`).
            Defaults to `"auto"`.
        uniform (bool, optional): Whether to sample weights from a uniform distribution.
            Defaults to False.
        gain (float, optional): Optional scaling gain applied during initialization.
            Defaults to 1.
        stateful (bool, optional): If True, retains hidden states across batches.
            Useful for sequence continuation tasks. Defaults to False.
        recurrent_keep_prob (float, optional): Dropout keep probability applied to
            the recurrent connection (`h_{t-1}`). Must be in (0, 1].
            Defaults to 1.0 (no dropout).
        zero_bias (bool): Initialize ordinary biases to zero (default True).
        bias (bool): Include bias parameters (default True).

    Returns:
        Tensor: Output tensor of shape:
            - `(batch, timesteps, hidden_size)` if `return_sequences=True`
            - `(batch, hidden_size)` otherwise
    """
    def __init__(self, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, zero_bias=True, bias=True):
        cell = GRUCell(hidden_size, activation, w_init, uniform, gain,
                       zero_bias=zero_bias, bias=bias)
        super().__init__(cell, hidden_size, return_sequences,
                         stateful=stateful, recurrent_keep_prob=recurrent_keep_prob)
