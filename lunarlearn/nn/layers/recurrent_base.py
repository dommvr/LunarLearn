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

    def _plan_load(self, plan, state, prefix):
        """Ignore legacy stream state, including in a nested recurrent layer."""
        state.pop("h_state", None)
        state.pop("c_state", None)
        super()._plan_load(plan, state, prefix)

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
        cell_reverse (BaseLayer, optional): Independent matching cell for the
            reverse direction (default None). Incompatible with stateful=True.

    Returns:
        Tensor: Output with hidden_size features per direction. See forward.

    Raises:
        ValueError: If the reverse cell shares the forward cell, differs in
            type or hidden size, or is supplied with stateful=True.
    """
    def __init__(self, cell_class, hidden_size, return_sequences=False,
                 activation="tanh", w_init="auto", uniform=False, gain=1,
                 stateful=False, recurrent_keep_prob=1.0, cell_reverse=None):
        super().__init__(trainable=True)
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        if isinstance(cell_class, BaseLayer):
            self.cell = cell_class
            self.cell_class = type(cell_class)
        else:
            self.cell_class = cell_class
            self.cell = cell_class(hidden_size, activation, w_init, uniform, gain)

        self.bidirectional = cell_reverse is not None
        if self.bidirectional:
            if stateful:
                raise ValueError("stateful=True cannot carry future context across batches "
                                 "with bidirectional=True. Pass initial_state explicitly instead.")
            if cell_reverse is self.cell or type(cell_reverse) is not self.cell_class:
                raise ValueError("cell_reverse must be a separate cell of the same type as cell")
            if cell_reverse.hidden_size != hidden_size:
                raise ValueError(f"cell_reverse.hidden_size must be {hidden_size}, got {cell_reverse.hidden_size}")
            self.cell_reverse = cell_reverse

        # Stateful and dropout options
        self.stateful = stateful
        self.recurrent_keep_prob = recurrent_keep_prob
        self.h_state = None  # persistent hidden state if stateful

    def _state_shape(self, batch_size):
        shape = (batch_size, self.hidden_size)
        return (2, *shape) if self.bidirectional else shape

    def _zero_state(self, batch_size):
        shape = self._state_shape(batch_size)
        h = ops.zeros(shape, dtype=backend.DTYPE)
        if isinstance(self.cell, LSTMCell):
            return h, ops.zeros(shape, dtype=backend.DTYPE)
        return h

    def reset_state(self, batch_size=None):
        """Clear stored state or allocate zeros for batch_size (int), including LSTM memory."""
        self.h_state = None if batch_size is None else self._zero_state(batch_size)

    def initialize(self, input_shape):
        """Initialize each cell for input_shape=(timesteps, features)."""
        timesteps, features = input_shape
        self.cell.initialize((features,))
        width = self.hidden_size
        if self.bidirectional:
            self.cell_reverse.initialize((features,))
            width *= 2
        self.output_shape = (timesteps, width) if self.return_sequences else (width,)

    def forward(self, inputs: Tensor, initial_state=None, return_state=False):
        """Unroll the cell with one recurrent dropout mask per sequence and direction.

        Args:
            inputs (Tensor): Sequence of shape (batch, timesteps, features).
            initial_state (Tensor, tuple or list, optional): Hidden state (batch, hidden_size)
                or LSTM pair (h, c) of that shape. Bidirectional states have
                shape (2, batch, hidden_size), forward first, reverse second. Defaults to stored state in
                stateful mode and zeros otherwise.
            return_state (bool): Also return the differentiable final state (default False).

        Returns:
            Tensor or tuple: Last hidden state or all hidden states stacked on
            axis 1, paired with the final state if requested. Bidirectional
            outputs concatenate forward and reverse features at matching times
            or the two terminal states. Final states follow initial_state layout.

        Raises:
            ValueError: If the LSTM state is not a pair (h, c), a state shape
                differs from the expected shape or recurrent_keep_prob is outside (0, 1].
        """
        batch_size = inputs.shape[0]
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

        expected = self._state_shape(batch_size)
        self._check_state_shape(h, expected, initial_state is None, "h" if is_lstm else None)
        if is_lstm:
            self._check_state_shape(c, expected, initial_state is None, "c")

        if self.bidirectional:
            start = (h[0], c[0]) if is_lstm else h[0]
            reverse_start = (h[1], c[1]) if is_lstm else h[1]
            forward, first = self._unroll(self.cell, inputs, start)
            backward, second = self._unroll(self.cell_reverse, inputs, reverse_start, reverse=True)
            out = ops.concatenate([forward, backward], axis=-1)
            if not return_state:
                return out
            if is_lstm:
                state = (ops.stack([first[0], second[0]]), ops.stack([first[1], second[1]]))
            else:
                state = ops.stack([first, second])
        else:
            out, state = self._unroll(self.cell, inputs, state)
            if self.stateful:
                # Only implicit carry between batches truncates backpropagation.
                self.h_state = tuple(t.detach() for t in state) if is_lstm else state.detach()
        return (out, state) if return_state else out

    def _unroll(self, cell, inputs, state, reverse=False):
        from lunarlearn.core.tensor.utils import RecurrentDropout

        is_lstm = isinstance(cell, LSTMCell)
        if is_lstm:
            h, c = state
        else:
            h = state
        dropout = RecurrentDropout(h.shape, self.recurrent_keep_prob, self.training)
        if not cell.is_initialized():
            cell.initialize((inputs.shape[-1],))

        # Share differentiable compute weights only for this sequence.
        cell._sequence_weights = cell._compute_weights()
        try:
            hs = []
            steps = range(inputs.shape[1])
            for t in reversed(steps) if reverse else steps:
                x_t = inputs[:, t, :]
                # Mask only the hidden connection, leaving the LSTM memory path intact.
                if is_lstm:
                    h, c = cell(x_t, (dropout(h), c))
                else:
                    h = cell(x_t, dropout(h))
                if self.return_sequences:
                    hs.append(h.astype(backend.DTYPE, copy=False))
        finally:
            del cell._sequence_weights

        # Align the lists before stacking without copying a reversed input tensor.
        if reverse and self.return_sequences:
            hs.reverse()
        out = ops.stack(hs, axis=1) if self.return_sequences else h
        return out, (h, c) if is_lstm else h
