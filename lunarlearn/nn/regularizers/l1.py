from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.core import ops


class L1(BaseRegularizer):
    """
    L1 Regularization.

    Adds a penalty proportional to the absolute value of each parameter tensor.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = float(lam)

    def loss(self, param):
        """Return the scalar λ * sum(abs(W)) for a parameter of any shape.

        The penalty uses master weights even inside autocast.
        """
        return ops.sum(ops.abs(param)) * self.lam