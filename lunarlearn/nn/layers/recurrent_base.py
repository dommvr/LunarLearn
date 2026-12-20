import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.lstmcell import LSTMCell
from lunarlearn.core import Tensor, ops



class _RecurrentLayer(BaseLayer):
    """Keep transient sequence state separate from model checkpoints."""

    def _named_state_items(self):
        for name, value in super()._named_state_items():
            if name not in ("h_state", "c_state"):
                yield name, value

    def load_state_dict(self, state):
        """Restore weights from a dict, ignoring legacy hidden and memory states.

        The current stream continues until reset_state() is called.
        """
        # Filter before BaseLayer can defer unknown keys on a lazy layer.
        super().load_state_dict({k: v for k, v in state.items() if k not in ("h_state", "c_state")})

    @staticmethod
    def _check_state_shape(state, expected, stored, name=None):
        if state.shape != expected:
            source = "stored state" if stored else "initial_state"
            if name is not None:
                source = f"{source} {name}"
            hint = "call reset_state() before changing the input shape" if stored else "provide a matching initial_state"
            raise ValueError(f"{source} has shape {state.shape}, but the input needs {expected}; {hint}")


class RecurrentBase(_RecurrentLayer):
    """
    Base class for all recurrent layers (RNN, GRU, LSTM).

    Handles sequence unrolling, mixed precision, stateful behavior,
    and recurrent dropout. Subclasses define their specific recurrent
    cell type (e.g., `RNNCell`, `GRUCell`, `LSTMCell`).

    Features:
        - Detached state across batches, excluded from state_dict() and cleared by reset_state()
        - Recurrent dropout with per-sequence masking
        - Autograd-compatible sequence unrolling
        - Mixed precision support

    Args:
        cell_class (type or BaseLayer): A cell class or configured cell instance.
        hidden_size (int): Number of hidden units.
        return_sequences (bool, optional): If True, returns all timesteps.
            Defaults to False.
        activation (str, optional): Activation function used in cell.
            Defaults to `"tanh"`.
        w_init (str, optional): Weight initialization method. Defaults to `"auto"`.
        uniform (bool, optional): Use uniform distribution for initialization.
            Defaults to False.
        gain (float, optional): Scaling gain for initialization. Defaults to 1.
        stateful (bool, optional): Retain hidden state across batches.
            Defaults to False.
        recurrent_keep_prob (float, optional): Dropout keep probability on hidden state.
            Defaults to 1.0.

    Returns:
        Tensor: Output of shape `(batch, timesteps, hidden_size)` or `(batch, hidden_size)`.
    """
    def __init__(self, cell_class, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0):
        super().__init__(trainable=True)
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        if isinstance(cell_class, BaseLayer):
            self.cell = cell_class
            self.cell_class = type(cell_class)
        else:
            self.cell_class = cell_class
            self.cell = cell_class(hidden_size, activation, w_init, uniform, gain)

        # Stateful and dropout options
        self.stateful = stateful
        self.recurrent_keep_prob = recurrent_keep_prob
        self.h_state = None  # persistent hidden state if stateful

    def _zero_state(self, batch_size):
        shape = (batch_size, self.hidden_size)
        h = ops.zeros(shape, dtype=backend.DTYPE)
        if isinstance(self.cell, LSTMCell):
            return h, ops.zeros(shape, dtype=backend.DTYPE)
        return h

    def reset_state(self, batch_size=None):
        """Clear stored state or allocate zeros for batch_size (int), including LSTM memory."""
        self.h_state = None if batch_size is None else self._zero_state(batch_size)

    def initialize(self, input_shape):
        """Initialize the cell for input_shape=(timesteps, features)."""
        timesteps, features = input_shape
        self.cell.initialize((features,))
        self.output_shape = (
            (timesteps, self.hidden_size)
            if self.return_sequences else
            (self.hidden_size,)
        )

    def forward(self, inputs: Tensor, initial_state=None, return_state=False):
        """Unroll the cell with one recurrent dropout mask per sequence.

        Args:
            inputs (Tensor): Sequence of shape (batch, timesteps, features).
            initial_state (Tensor, tuple or list, optional): Hidden state (batch, hidden_size)
                or LSTM pair (h, c) of that shape. Defaults to stored state in
                stateful mode and zeros otherwise.
            return_state (bool): Also return the differentiable final state (default False).

        Returns:
            Tensor or tuple: Last hidden state or all hidden states stacked on
            axis 1, paired with the final state if requested.

        Raises:
            ValueError: If the LSTM state is not a pair (h, c), a state shape
                differs from (batch, hidden_size) or recurrent_keep_prob is outside (0, 1].
        """
        from lunarlearn.core.tensor.utils import RecurrentDropout

        batch_size, timesteps, _ = inputs.shape
        state = initial_state
        if state is None and self.stateful:
            state = self.h_state
        if state is None:
            state = self._zero_state(batch_size)

        is_lstm = isinstance(self.cell, LSTMCell)
        if is_lstm:
            if not isinstance(state, (tuple, list)) or len(state) != 2:
                received = type(state).__name__
                if isinstance(state, (tuple, list)):
                    received += f" of length {len(state)}"
                elif isinstance(state, Tensor):
                    received += f" of shape {state.shape}"
                raise ValueError(
                    f"LSTM initial_state must be a pair (h, c) of hidden and cell states, got {received}"
                )
            h, c = state
        else:
            h = state

        expected = (batch_size, self.hidden_size)
        self._check_state_shape(h, expected, initial_state is None, "h" if is_lstm else None)
        if is_lstm:
            self._check_state_shape(c, expected, initial_state is None, "c")

        dropout = RecurrentDropout(expected, self.recurrent_keep_prob, self.training)
        if not self.cell.is_initialized():
            self.cell.initialize((inputs.shape[-1],))

        # Keep the normal cell call path while sharing one differentiable copy
        # per parameter. Never reuse that graph after an optimizer or dtype change.
        self.cell._sequence_weights = self.cell._compute_weights()
        try:
            hs = []
            for t in range(timesteps):
                x_t = inputs[:, t, :]
                # Mask only the hidden connection, leaving the LSTM memory path intact.
                if is_lstm:
                    h, c = self.cell(x_t, (dropout(h), c))
                else:
                    h = self.cell(x_t, dropout(h))
                if self.return_sequences:
                    hs.append(h.astype(backend.DTYPE, copy=False))

        finally:
            del self.cell._sequence_weights

        state = (h, c) if is_lstm else h
        if self.stateful:
            # Only implicit carry between batches truncates backpropagation.
            self.h_state = (h.detach(), c.detach()) if is_lstm else h.detach()

        out = ops.stack(hs, axis=1) if self.return_sequences else h
        return (out, state) if return_state else out
