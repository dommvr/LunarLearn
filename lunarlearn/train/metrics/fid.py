import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _activation_moments, _matrix_sqrt, _mean_covariance
from lunarlearn.core import Tensor



def _cpu_moments(features):
    n, mean, m2 = _activation_moments(features)
    return n, backend.to_device(mean, "cpu"), backend.to_device(m2, "cpu")


def _combine(left, right):
    na, a, ma = left
    nb, b, mb = right
    n = na + nb
    delta = b - a
    # Chan's correction accounts for the shift between the two batch means.
    return n, a + delta * (nb / n), ma + mb + np.outer(delta, delta) * (na * nb / n)


class FID(BaseMetric):
    """Frechet Inception Distance between two sets of feature vectors.

    For features (N, D) and (M, D), return ||mu_a - mu_b||^2 +
    tr(A + B - 2 sqrt(A B)), with sample covariances A and B.
    Merge counts, means and centered scatter matrices independently
    for each set using Chan's formula. No feature batches are retained.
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
        return self._result(*self._statistics(preds, targets))

    def update(self, preds, targets, **kwargs):
        """Accumulate both feature sets and return batch FID, or 0.0 for a singleton.

        value() requires at least two accumulated samples in each set.
        """
        batch = self._statistics(preds, targets)
        self._state = batch if self._state is None else self._merge(self._state, batch)
        self.count += 1
        if min(batch[0][0], batch[1][0]) < 2:
            return 0.0
        return self._result(*batch)

    def _statistics(self, preds, targets):
        return _cpu_moments(preds), _cpu_moments(targets)

    def _merge(self, state, batch):
        return tuple(_combine(a, b) for a, b in zip(state, batch, strict=True))

    def _result(self, real, generated):
        mu_r, cov_r = _mean_covariance(real, self.eps)
        mu_g, cov_g = _mean_covariance(generated, self.eps)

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