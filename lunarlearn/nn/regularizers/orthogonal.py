from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _unit_matrix
from lunarlearn.core import ops


class Orthogonal(BaseRegularizer):
    """
    Encourage orthogonal columns with λ * ||WᵀW - I||_F².

    Each row of W holds one Dense neuron's incoming weights or one
    Conv2D output filter, as identified by param.unit_axes.

    Args:
        lam (float): Penalty strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """

    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = float(lam)

    def loss(self, param):
        """Return the scalar Gram penalty on the unit matrix of param.

        Use master weights even when called directly inside autocast.
        """
        W_flat = _unit_matrix(param)
        WT_W = ops.matmul(ops.transpose(W_flat), W_flat)
        I = ops.eye(WT_W.shape[0])
        return self.lam * ops.sum((WT_W - I) ** 2)