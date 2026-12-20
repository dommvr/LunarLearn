from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.nn.regularizers.l1 import L1
from lunarlearn.nn.regularizers.l2 import L2

class ElasticNet(BaseRegularizer):
    """
    Combined L1 + L2 regularization (Elastic Net).

    Args:
        lam1 (float): L1 strength (default: 1e-4).
        lam2 (float): L2 strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.

    Loss = λ₁ * ||W||₁ + 0.5 * λ₂ * ||W||₂²
    """
    def __init__(self, lam1=1e-4, lam2=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.l1 = L1(lam1)
        self.l2 = L2(lam2)

    def loss(self, param):
        """Return the scalar L1 + L2 penalty for a parameter of any shape.

        Both terms use master weights even inside autocast.
        """
        return self.l1.loss(param) + self.l2.loss(param)