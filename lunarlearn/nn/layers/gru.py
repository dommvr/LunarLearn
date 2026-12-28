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
        return_sequences (bool): Return all steps instead of terminal states (default False).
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

        bidirectional (bool): Process both directions with independent weights
            and recurrent dropout masks (default False).

    For x shaped (B, T, F), each direction applies the same GRUCell equations
    in its own time order. Following Schuster and Paliwal (1997), the two
    directions use separate recurrences. We concatenate their hidden states:
    y[t] = concat(h_forward[t], h_reverse[t]) or, for terminal output,
    y = concat(h_forward[T-1], h_reverse[0]). All T steps include any padding.
    Unlike torch.nn.GRU, reset precedes the recurrent product and z weights
    the candidate: h = (1-z)*h_prev + z*candidate.

    Returns:
        Tensor of shape (B, T, D*H) or (B, D*H), where H is hidden_size and
        D is 1 or 2. With return_state=True, also return h,
        shaped like initial_state: (B, H) or (2, B, H), forward then reverse.

    Raises:
        ValueError: For stateful bidirectional use, invalid initial state shape
            or recurrent_keep_prob outside (0, 1].

    Example:
        >>> from lunarlearn.core import ops
        >>> layer = GRU(8, bidirectional=True)
        >>> y, h = layer(ops.zeros((3, 5, 4)), return_state=True)
        >>> y.shape, h.shape
        ((3, 16), (2, 3, 8))
    """
    def __init__(self, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, zero_bias=True, bias=True,
                 bidirectional=False):
        options = dict(zero_bias=zero_bias, bias=bias)
        args = (hidden_size, activation, w_init, uniform, gain)
        cell = GRUCell(*args, **options)
        reverse = GRUCell(*args, **options) if bidirectional else None
        super().__init__(cell, hidden_size, return_sequences, stateful=stateful,
                         recurrent_keep_prob=recurrent_keep_prob, cell_reverse=reverse)
