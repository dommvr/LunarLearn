from lunarlearn.nn.layers.recurrent_base import RecurrentBase
from lunarlearn.nn.layers.lstmcell import LSTMCell

class LSTM(RecurrentBase):
    """
    Long Short-Term Memory (LSTM) layer.

    Extends `RecurrentBase` to manage both hidden and cell states using an `LSTMCell`.
    Supports stateful sequence processing, recurrent dropout, and mixed precision.

    Stateful batches must keep the same size until reset_state() is called.
    Saving or loading a state_dict leaves the running state untouched.

    Args:
        hidden_size (int): Number of hidden units.
        return_sequences (bool): Return all steps instead of terminal states (default False).
        activation (str, optional): Activation function for the candidate cell state.
            Defaults to `"tanh"`.
        w_init (str, optional): Weight initialization strategy. Defaults to `"auto"`.
        uniform (bool, optional): Use uniform initialization. Defaults to False.
        gain (float, optional): Initialization gain. Defaults to 1.
        stateful (bool, optional): Retain hidden and cell states across batches.
            Defaults to False.
        recurrent_keep_prob (float, optional): Dropout keep probability for recurrent state.
            Defaults to 1.0.
        zero_bias (bool): Initialize ordinary biases to zero (default True).
        bias (bool): Include bias parameters (default True).
        forget_bias (float): Total forget offset split across both biases (default 1.0).
        bidirectional (bool): Process both directions with independent weights
            and recurrent dropout masks (default False).

    For x shaped (B, T, F), each direction applies the same LSTMCell equations
    in its own time order. Following Schuster and Paliwal (1997), the two
    directions use separate recurrences. We concatenate their hidden states:
    y[t] = concat(h_forward[t], h_reverse[t]) or, for terminal output,
    y = concat(h_forward[T-1], h_reverse[0]). All T steps include any padding.
    Unlike PyTorch, the final state is optional and a single direction has no
    leading direction axis.

    Returns:
        Tensor of shape (B, T, D*H) or (B, D*H), where H is hidden_size and
        D is 1 or 2. With return_state=True, also return (h, c), each
        shaped like initial_state: (B, H) or (2, B, H), forward then reverse.

    Raises:
        ValueError: For stateful bidirectional use, invalid initial state shape
            or recurrent_keep_prob outside (0, 1].

    Example:
        >>> from lunarlearn.core import ops
        >>> layer = LSTM(8, bidirectional=True)
        >>> y, (h, c) = layer(ops.zeros((3, 5, 4)), return_state=True)
        >>> y.shape, h.shape
        ((3, 16), (2, 3, 8))
    """
    def __init__(self, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, zero_bias=True, forget_bias=1.0, bias=True,
                 bidirectional=False):
        options = dict(zero_bias=zero_bias, forget_bias=forget_bias, bias=bias)
        args = (hidden_size, activation, w_init, uniform, gain)
        cell = LSTMCell(*args, **options)
        reverse = LSTMCell(*args, **options) if bidirectional else None
        super().__init__(cell, hidden_size, return_sequences, stateful=stateful,
                         recurrent_keep_prob=recurrent_keep_prob, cell_reverse=reverse)
