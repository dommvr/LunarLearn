import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _activation_stats, _matrix_sqrt
from lunarlearn.core import Tensor



class FID(BaseMetric):
    """Frechet Inception Distance between two sets of feature vectors.

    eps (float, default 1e-12) stabilizes the sample covariance denominator.
    """
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, preds: Tensor, targets: Tensor):
        """Return the squared mean distance plus the covariance trace term.

        Inputs are tensors or arrays (N, D) and (M, D). Fewer than two
        samples or inputs of the wrong rank raise ValueError.
        """
        mu_r, cov_r = _activation_stats(preds, self.eps)
        mu_g, cov_g = _activation_stats(targets, self.eps)

        # mean difference term
        diff = mu_r - mu_g
        diff_sq = float(diff @ diff)

        xp = backend.get_array_module(cov_r, cov_g)
        # AB and BA share eigenvalues. With A = sqrt(R) and B = sqrt(R) G,
        # tr(sqrtm(R G)) = tr(sqrt(sqrt(R) G sqrt(R))). Only the latter
        # product is guaranteed symmetric PSD, so we can use eigvalsh.
        root = _matrix_sqrt(cov_r)
        product = root @ cov_g @ root
        eigenvalues = xp.linalg.eigvalsh((product + product.T) / 2)
        trace_sqrt = float(xp.sqrt(xp.maximum(eigenvalues, 0)).sum())

        trace_r = float(xp.trace(cov_r))
        trace_g = float(xp.trace(cov_g))

        fid_value = diff_sq + trace_r + trace_g - 2.0 * trace_sqrt

        # numerical noise can make this slightly negative
        if fid_value < 0:
            fid_value = 0.0

        return float(fid_value)