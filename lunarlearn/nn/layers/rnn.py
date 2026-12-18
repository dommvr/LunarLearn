from lunarlearn.nn.layers.recurrent_base import RecurrentBase
from lunarlearn.nn.layers.rnncell import RNNCell


class RNN(RecurrentBase):
    """
    Vanilla RNN layer.

    Sequentially applies an `RNNCell` across timesteps to process sequential data.
    Supports:
        - Stateful hidden states
        - Recurrent dropout
        - Mixed precision

    Stateful batches must keep the same size until reset_state() is called.
    Saving or loading a state_dict leaves the running state untouched.

    Args:
        hidden_size (int): Number of hidden units.
        return_sequences (bool, optional): Return full sequence or only last state.
            Defaults to False.
        activation (str, optional): Activation function (default: `"tanh"`).
        w_init (str, optional): Weight initialization method. Defaults to `"auto"`.
        uniform (bool, optional): Use uniform initialization. Defaults to False.
        gain (float, optional): Scaling gain. Defaults to 1.
        stateful (bool, optional): Retain hidden states across batches. Defaults to False.
        recurrent_keep_prob (float, optional): Dropout keep probability for hidden state.
            Defaults to 1.0.
        zero_bias (bool): Initialize ordinary biases to zero (default True).
        bias (bool): Include bias parameters (default True).
    """
    def __init__(self, hidden_size, return_sequences=False, activation="tanh",
                 w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, zero_bias=True, bias=True):
        cell = RNNCell(hidden_size, activation, w_init, uniform, gain,
                       zero_bias=zero_bias, bias=bias)
        super().__init__(cell, hidden_size, return_sequences,
                         stateful=stateful, recurrent_keep_prob=recurrent_keep_prob)
