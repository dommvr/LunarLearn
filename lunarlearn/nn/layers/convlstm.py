import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.recurrent_base import _RecurrentLayer
from lunarlearn.nn.layers.convlstm_cell import ConvLSTMCell
from lunarlearn.core import Tensor, ops



class ConvLSTM(_RecurrentLayer):
    """Unroll convolutional LSTM gates over (batch, time, channels, H, W).

    Split Conv2D(concat(x, h_prev)) along channels in i, f, o, g order.
    With sigmoid gates i, f, o and tanh candidate g, the update is
    c = f * c_prev + i * g and h = o * tanh(c).
    Running states are excluded from state_dict() and survive weight loads.
    Call reset_state() before changing batch size or spatial dimensions.

    Args:
        hidden_channels (int): Channels in each hidden and memory state.
        kernel_size (int or tuple): Gate kernel size (default 3).
        padding (int or str): Padding preserving spatial size (default "same").
        bias (bool): Include gate biases (default True).
        return_sequences (bool): Return all hidden maps (default False).
        stateful (bool): Carry detached states between batches (default False).
        recurrent_keep_prob (float): Hidden keep probability in (0, 1] (default 1).
    """
    def __init__(self,
                 hidden_channels: int,
                 kernel_size: int | tuple = 3,
                 padding: int | str = "same",
                 bias: bool = True,
                 return_sequences: bool = False,
                 stateful: bool = False,
                 recurrent_keep_prob: float = 1.0):
        super().__init__(trainable=True)

        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.bias = bias

        self.return_sequences = return_sequences
        self.stateful = stateful
        self.recurrent_keep_prob = recurrent_keep_prob

        self.cell = ConvLSTMCell(
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias
        )

        # persistent states if stateful
        self.h_state = None
        self.c_state = None

    def reset_state(self, batch_size=None, spatial_shape=None, dtype=None):
        """
        Reset internal state (h_state, c_state).

        If batch_size and spatial_shape are provided, pre-allocate state of
        shape (batch_size, hidden_channels, H, W). The dtype defaults to
        the backend dtype.
        """
        xp = backend.xp
        if batch_size is None or spatial_shape is None:
            self.h_state = None
            self.c_state = None
            return

        dtype = backend.DTYPE if dtype is None else dtype
        C_h = self.hidden_channels
        H, W = spatial_shape
        h = xp.zeros((batch_size, C_h, H, W), dtype=dtype)
        c = xp.zeros((batch_size, C_h, H, W), dtype=dtype)
        self.h_state = Tensor(h, requires_grad=False, dtype=dtype)
        self.c_state = Tensor(c, requires_grad=False, dtype=dtype)

    def initialize(self, input_shape):
        """
        input_shape: (T, C_in, H, W) (no batch dim)
        """
        T, C_in, H, W = input_shape

        # cell output: (C_h, H, W)
        self.cell.initialize((C_in, H, W))

        if self.return_sequences:
            self.output_shape = (T, self.hidden_channels, H, W)
        else:
            self.output_shape = (self.hidden_channels, H, W)

    def forward(self, x: Tensor) -> Tensor:
        """
        Return (B, C_h, H, W) or (B, T, C_h, H, W) from x of shape (B, T, C_in, H, W).

        Raises:
            ValueError: If stored maps differ from (B, C_h, H, W) or the
                recurrent keep probability is outside (0, 1].
        """
        xp = backend.xp
        from lunarlearn.core.tensor import RecurrentDropout

        B, T, C_in, H, W = x.shape

        # initialize or reuse states
        if self.stateful and self.h_state is not None and self.c_state is not None:
            h = self.h_state
            c = self.c_state
            expected = (B, self.hidden_channels, H, W)
            self._check_state_shape(h, expected, stored=True)
            self._check_state_shape(c, expected, stored=True)
        else:
            h = Tensor(xp.zeros((B, self.hidden_channels, H, W), dtype=x.dtype),
                       requires_grad=False, dtype=x.dtype)
            c = Tensor(xp.zeros((B, self.hidden_channels, H, W), dtype=x.dtype),
                       requires_grad=False, dtype=x.dtype)

        hs = []

        # Recurrent dropout mask over h (one mask per sequence)
        dropout = RecurrentDropout(
            (B, self.hidden_channels, H, W),
            self.recurrent_keep_prob,
            self.training
        )

        for t in range(T):
            x_t = x[:, t, :, :, :]  # (B, C_in, H, W)

            # recurrent dropout on hidden state
            h = dropout(h)

            # ConvLSTM step
            h, c = self.cell.forward(x_t, h, c)

            if self.return_sequences:
                hs.append(h.astype(backend.DTYPE, copy=False))

        # handle stateful
        if self.stateful:
            # Truncate backpropagation at the batch boundary.
            self.h_state = h.detach()
            self.c_state = c.detach()

        # output formatting
        if self.return_sequences:
            # (T, B, C, H, W) -> (B, T, C, H, W)
            out = ops.stack(hs, axis=1)
        else:
            out = h  # last hidden state (B, C_h, H, W)

        return out