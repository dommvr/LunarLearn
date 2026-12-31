from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops
from lunarlearn.core.tensor.utils import ensure_tensor


class Embedding(BaseLayer):
    """Map integer IDs of shape (*) to rows of W, returning (*, emb_dim).

    Parameters
    ----------
    vocab_size, emb_dim : int
        Number of rows and features per row.
    padding_idx : int or None, default=None
        Row in [-vocab_size, vocab_size) initialized to zero. Lookups add
        no gradient to this row, but other uses of W may update it.
    keep_prob : float, default=1.0
        Probability of retaining each output element during training.

    Raises
    ------
    ValueError
        If either dimension is not a positive integer or padding_idx is
        outside the table or nonintegral. Booleans are invalid.
    """

    def __init__(self, vocab_size, emb_dim, padding_idx=None, keep_prob=1.0):
        super().__init__(trainable=True)
        for name, value in (("vocab_size", vocab_size), ("emb_dim", emb_dim)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        vocab_size = int(vocab_size)
        if padding_idx is not None:
            if (isinstance(padding_idx, bool) or not isinstance(padding_idx, Integral)
                    or not -vocab_size <= padding_idx < vocab_size):
                raise ValueError(f"padding_idx must be an integer in [{-vocab_size}, {vocab_size}), got {padding_idx!r}")
            padding_idx = int(padding_idx) % vocab_size
        self.vocab_size = vocab_size
        self.emb_dim = int(emb_dim)
        self.padding_idx = padding_idx
        self.keep_prob = keep_prob

    def initialize(self, input_shape):
        """Create the vocabulary table independently of the input dimensions."""
        xp = backend.xp
        scale = 1 / xp.sqrt(self.emb_dim)
        W = xp.random.randn(self.vocab_size, self.emb_dim) * scale
        if self.padding_idx is not None:
            W[self.padding_idx] = 0
        self.W = Parameter(W, requires_grad=True)
        self.output_shape = (*input_shape, self.emb_dim)
        self._apply_param_settings()

    def forward(self, x: Tensor) -> Tensor:
        """Return W[x] with dropout.

        Args:
            x (Tensor or array): Integer IDs of any shape (*). A NumPy or CuPy
                array gives the same result as a Tensor of its values.

        Returns:
            Tensor: Selected rows, shape (*, emb_dim).

        Raises:
            IndexError: For IDs outside [0, vocab_size).
        """
        if backend.is_array(x):
            # Keep the integer dtype, because the default would turn IDs into floats.
            x = ensure_tensor(x, dtype=x.dtype, like=self.W)
        # Both backends wrap negative indices and CuPy also wraps positive overflow.
        invalid = (x.data < 0) | (x.data >= self.vocab_size)
        if invalid.any():
            index = x.data[invalid][0].item()
            raise IndexError(f"Expected an index in [0, {self.vocab_size}), got {index}")
        if self.W is None:
            self.initialize(x.shape[1:])
        self.output_shape = (*x.shape[1:], self.emb_dim)
        W = self.W.to_compute()
        out = W[x]
        if self.padding_idx is not None and out.requires_grad:
            # Mask before gather backward accumulates repeated IDs into the shared table.
            padding = x.data == self.padding_idx

            def mask_padding(grad):
                if isinstance(grad, Tensor):
                    # create_graph=True: keep the mask in the graph of the gradient
                    return ops.where(padding[..., None], 0, grad)
                masked = grad.copy()
                masked[padding] = 0
                return masked

            out.register_grad_hook(mask_padding)
        out = ops.dropout(out, self.keep_prob, training=self.training)

        return out

