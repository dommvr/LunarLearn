from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _unit_matrix
from lunarlearn.core import ops


class NuclearNorm(BaseRegularizer):
    """
    Nuclear Norm Regularizer.
    Encourages low-rank weights by penalizing the sum of singular values.

    Rows of W follow param.unit_axes, one per Dense neuron or Conv2D filter.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = float(lam)

    def loss(self, param):
        """Return the scalar λ * sum_i σ_i(W) for the unit matrix of param.

        Use master weights even when called directly inside autocast.
        """
        W_flat = _unit_matrix(param)
        _, s, _ = ops.svd(W_flat)
        return self.lam * ops.sum(s)