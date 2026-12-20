import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.core import ops


class L2(BaseRegularizer):
    """
    L2 Regularization (Weight Decay).
    Penalizes large weights by adding 0.5 * λ * ||W||².

    Args:
        lam (float): Regularization strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        xp = backend.xp
        super().__init__(combine_mode=combine_mode)
        self.lam = xp.array(lam, dtype=backend.DTYPE)

    def loss(self, param):
        """Compute L2 regularization loss for a single parameter tensor."""
        return ops.sum(ops.power(param, 2)) * (0.5 * self.lam)