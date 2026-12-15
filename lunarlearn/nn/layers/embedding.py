import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class Embedding(BaseLayer):
    """Map integer IDs of shape (*) to rows of W, returning (*, emb_dim).

    Parameters
    ----------
    vocab_size, emb_dim : int
        Number of rows and features per row.
    padding_idx : int or None, default=None
        Optional row initialized to zero and excluded from gradient updates.
    keep_prob : float, default=1.0
        Probability of retaining each output element during training.
    """

    def __init__(self, vocab_size, emb_dim, padding_idx=None, keep_prob=1.0):
        super().__init__(trainable=True)
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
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
        if self.padding_idx is not None:
            self.W.register_grad_hook(self._mask_padding)
        self.output_shape = (*input_shape, self.emb_dim)
        self._apply_param_settings()

    def _mask_padding(self, grad):
        masked = grad.copy()
        masked[self.padding_idx] = 0
        return masked

    def forward(self, x: Tensor) -> Tensor:
        """Return W[x] with dropout, raising IndexError for IDs outside the vocabulary."""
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
        out = ops.dropout(out, self.keep_prob, training=self.training)

        return out

