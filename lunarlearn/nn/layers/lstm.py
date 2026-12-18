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
        return_sequences (bool, optional): Whether to return all timesteps or only the last.
            Defaults to False.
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
    """
    def __init__(self, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, zero_bias=True, forget_bias=1.0, bias=True):
        cell = LSTMCell(hidden_size, activation, w_init, uniform, gain,
                        zero_bias=zero_bias, forget_bias=forget_bias, bias=bias)
        super().__init__(cell, hidden_size, return_sequences,
                         stateful=stateful, recurrent_keep_prob=recurrent_keep_prob)
