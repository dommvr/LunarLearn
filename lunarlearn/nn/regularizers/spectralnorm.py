import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _unit_matrix
from lunarlearn.core import Tensor, ops


class SpectralNorm(BaseRegularizer):
    """
    Spectral Norm Regularizer.
    Penalizes the largest singular value (σ_max) of a parameter.

    Rows of W follow param.unit_axes, one per Dense neuron or Conv2D filter.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        n_iter (int): Power iteration steps (default: 1).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, lam=1e-4, n_iter=1, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = backend.xp.array(lam, dtype=backend.DTYPE)
        self.n_iter = n_iter

    def _spectral_norm(self, param):
        """Approximate σ_max(W) via power iteration."""
        W_flat = _unit_matrix(param)
        u = Tensor.randn((W_flat.shape[0], 1))
        for _ in range(self.n_iter):
            v = ops.normalize(ops.matmul(ops.transpose(W_flat), u))
            u = ops.normalize(ops.matmul(W_flat, v))
        sigma = ops.matmul(ops.transpose(u), ops.matmul(W_flat, v))
        return ops.squeeze(sigma)

    def loss(self, param):
        """Estimate the scalar λ * σ_max(W) for the unit matrix of param.

        Direct calls inherit autocast. Use regularizer(model) for master precision.
        """
        return self.lam * self._spectral_norm(param)