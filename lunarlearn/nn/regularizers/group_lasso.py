from lunarlearn.core import ops
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer


class GroupLasso(BaseRegularizer):
    """Penalize whole rows or output filters to encourage group sparsity.

    Args:
        lam (float): Penalty strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def loss(self, param):
        """Return lam * sum_g sqrt(|g|) * ||g||_2 for groups along axis zero.

        Each slice of a (G, ...) weight forms one group. The scalar penalty
        uses the zero subgradient for a group of all zeros.
        """
        groups = ops.reshape(param, (param.shape[0], -1))
        norms = ops.norm(groups, axis=1, eps=0)
        return ops.sum(norms) * (self.lam * groups.shape[1] ** 0.5)
