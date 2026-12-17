import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor


class DropPath(BaseLayer):
    """Drop entire residual paths independently for each sample.

    Parameters
    ----------
    keep_prob : float, default=0.9
        Probability p of retaining a path. Training returns x * Bernoulli(p) / p.

    Raises
    ------
    ValueError
        If keep_prob is outside (0, 1].
    """

    def __init__(self, keep_prob: float = 0.9):
        super().__init__(trainable=False)

        if not (0.0 < keep_prob <= 1.0):
            raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")

        self.keep_prob = keep_prob

    def initialize(self, input_shape):
        """Preserve the non-batch input shape."""
        self.output_shape = input_shape

    def forward(self, A_prev: Tensor) -> Tensor:
        """Return a tensor shaped (B, ...) like A_prev, unchanged in evaluation."""
        xp = backend.xp
        if not self.training or self.keep_prob == 1.0:
            return A_prev

        shape = (A_prev.shape[0],) + (1,) * (A_prev.ndim - 1)
        mask = (xp.random.rand(*shape) < self.keep_prob).astype(A_prev.dtype)
        mask = Tensor(mask, requires_grad=False, dtype=A_prev.dtype)
        scale = Tensor(1.0 / self.keep_prob, requires_grad=False, dtype=A_prev.dtype)

        return (A_prev * mask) * scale