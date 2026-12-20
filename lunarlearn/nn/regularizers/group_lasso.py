from lunarlearn.core import ops
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _unit_matrix


class GroupLasso(BaseRegularizer):
    """Penalize whole output units to encourage group sparsity.

    Args:
        lam (float): Penalty strength (default: 1e-4).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def loss(self, param):
        """Return lam * sum_g sqrt(|g|) * ||g||_2 over output units.

        Each Dense neuron or Conv2D output filter forms one group g
        according to param.unit_axes. A zero group has zero subgradient.
        The scalar penalty uses master weights even inside autocast.
        """
        groups = _unit_matrix(param)
        norms = ops.norm(groups, axis=1, eps=0)
        return ops.sum(norms) * (self.lam * groups.shape[1] ** 0.5)
