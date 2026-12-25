import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, ClusterMixin, _check_finite_state, _check_fitted, _check_X, _column_mean,
)
from lunarlearn.ml.cluster.kmeans import KMeans
from lunarlearn.ml.cluster.utils import _check_n_clusters, _check_spread
from lunarlearn.core import Tensor

# Largest number of elements in a temporary array (components, samples, features).
_BLOCK_SIZE = 2**22


def _blocks(X, k):
    """
    Yield slices of the rows of X (n, d) for computations that need arrays (k, rows, d).

    All components are computed at once, which is fast, but for all samples such an array would be
    k times larger than X. The blocks limit it to _BLOCK_SIZE elements, 16 MB in float32.
    """
    n_samples, n_features = X.shape
    rows = max(_BLOCK_SIZE // (k * n_features), 1)
    for start in range(0, n_samples, rows):
        yield slice(start, start + rows)


def _cholesky(matrices):
    """
    Return lower triangular L with L @ L.T = matrix for a stack of matrices (k, d, d).

    Matrices that are not positive definite give a result that _is_positive_definite recognizes,
    and do not affect the others.
    """
    xp = backend.xp
    try:
        return xp.linalg.cholesky(matrices)
    except np.linalg.LinAlgError:
        # CuPy marks only the wrong matrices. NumPy rejects the whole stack, so find them one by
        # one.
        if len(matrices) == 1:
            return xp.full_like(matrices, xp.nan)
        return xp.concatenate([_cholesky(matrix[None]) for matrix in matrices])


def _is_positive_definite(L):
    """Check the results of _cholesky (k, d, d) and return booleans (k,)."""
    # The diagonal of a valid factor is positive. A failure leaves NaN or, in CuPy, sometimes 0,
    # and both comparisons are False.
    return (backend.xp.diagonal(L, axis1=1, axis2=2) > 0).all(axis=1)


class GaussianMixture(Estimator, ClusterMixin):
    """
    Gaussian Mixture Model with full covariance, fit by EM.

    The density is a weighted sum of k normal distributions with d features:

        p(x) = sum_j w_j N(x | mu_j, S_j)
        log N(x | mu, S) = -1/2 [d log(2 pi) + log det S + (x - mu)^T S^-1 (x - mu)].

    Every iteration of EM (expectation-maximization) has two steps. The E-step computes the
    responsibilities r_ij = w_j N(x_i | mu_j, S_j) / p(x_i), the probabilities that sample i comes
    from component j. The M-step computes w_j, mu_j and S_j as the share, the mean and the
    covariance of the samples with the weights r_ij. The likelihood of the data does not decrease.

    Parameters
    ----------
    n_components : int
        Number of mixture components, at most the number of samples. Defaults to 1.
    max_iter : int
        Maximum number of EM iterations. Defaults to 100.
    tol : float
        EM stops when the mean log-likelihood of a sample changes by less than tol. Defaults to
        1e-3.
    reg_covar : float
        Added to the diagonal of every covariance in the M-step. Without it the covariance of equal
        samples would be 0 and their density infinite. covariances_ contain it, and the density
        uses covariances_ as they are. Defaults to 1e-6.

    Attributes
    ----------
    weights_ : array of shape (n_components,)
        Shares w_j of the components with the sum 1.
    means_ : array of shape (n_components, n_features)
    covariances_ : array of shape (n_components, n_features, n_features)
    converged_ : bool
        Whether EM stopped because of tol.
    n_iter_ : int
        Number of EM iterations.
    lower_bound_ : float
        Mean log-likelihood of a training sample in the last E-step.

    Notes
    -----
    A covariance that is not positive definite gets reg_covar on the diagonal once more when the
    density is computed. If this does not help, the component gets the log-density -1e12, so it is
    never chosen unless all components are like this.

    Examples
    --------
    >>> model = GaussianMixture(n_components=3).fit(X)
    >>> model.predict_proba(X_new)
    """

    def __init__(
        self,
        n_components: int = 1,
        max_iter: int = 100,
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
    ):
        xp = backend.xp
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)

        self.weights_: xp.ndarray | None = None      # (k,)
        self.means_: xp.ndarray | None = None        # (k, d)
        self.covariances_: xp.ndarray | None = None  # (k, d, d)

        self.converged_: bool = False
        self.n_iter_: int = 0
        self.lower_bound_: float | None = None       # final log-likelihood per sample

    def _init_params(self, X_arr: backend.xp.ndarray):
        """Return the first weights, means and covariances for centered X."""
        xp = backend.xp
        n_samples, n_features = X_arr.shape
        k = self.n_components

        # init means with KMeans
        km = KMeans(n_clusters=k, max_iter=20, n_init=1, init="k-means++")
        means = km.fit(X_arr).cluster_centers_.copy()

        # equal weights
        weights = xp.full((k,), 1.0 / k, dtype=backend.DTYPE)

        # covariances: global empirical + reg_covar
        cov_global = X_arr.T @ X_arr / max(n_samples - 1, 1)  # (d, d)
        cov_global += self.reg_covar * xp.eye(n_features, dtype=backend.DTYPE)
        covariances = xp.stack([cov_global] * k)

        return weights, means, covariances

    def _estimate_log_gaussian_prob(
        self,
        X_arr: backend.xp.ndarray,
        means: backend.xp.ndarray,
        covariances: backend.xp.ndarray,
    ) -> backend.xp.ndarray:
        """
        Compute log N(x | mean_k, cov_k) for all samples and components.

        X_arr: (n, d)
        means: (k, d)
        covariances: (k, d, d)
        Returns:
            log_prob: (n, k)
        """
        xp = backend.xp
        n_samples, n_features = X_arr.shape
        k = means.shape[0]

        L = _cholesky(covariances)
        failed = ~_is_positive_definite(L)
        if failed.any():
            # fallback: add larger reg only to these components
            larger = covariances[failed] + self.reg_covar * xp.eye(n_features, dtype=backend.DTYPE)
            L[failed] = _cholesky(larger)
            failed = ~_is_positive_definite(L)
            L[failed] = xp.eye(n_features, dtype=backend.DTYPE)  # any valid matrix, see below

        # cov = L L^T, so det(cov) = det(L)^2 = prod_i L_ii^2 and
        # diff^T cov^{-1} diff = |L^{-1} diff|^2
        half_logdet = xp.log(xp.diagonal(L, axis1=1, axis2=2)).sum(axis=1)  # (k,)
        L_inv_T = xp.linalg.inv(L).transpose(0, 2, 1)

        log_prob = xp.empty((n_samples, k), dtype=backend.DTYPE)
        for block in _blocks(X_arr, k):
            diff = X_arr[block] - means[:, None, :]    # (k, b, d)
            mahal = ((diff @ L_inv_T) ** 2).sum(axis=2)  # (k, b)
            log_prob[block] = -0.5 * mahal.T

        log_prob -= 0.5 * n_features * math.log(2.0 * math.pi) + half_logdet
        # give up on the remaining components, set very low prob
        return xp.where(failed, xp.asarray(-1e12, dtype=backend.DTYPE), log_prob)

    def _e_step(
        self,
        X_arr: backend.xp.ndarray,
        weights: backend.xp.ndarray,
        means: backend.xp.ndarray,
        covariances: backend.xp.ndarray,
    ):
        """
        E-step: compute the log density and the log responsibilities.

        Returns:
            log_density: (n,), log p(x_i) = log sum_k pi_k N(x_i | mean_k, cov_k)
            log_resp: (n, k), log r_ik = log pi_k + log N(x_i | mean_k, cov_k) - log p(x_i)
        """
        xp = backend.xp
        log_gauss = self._estimate_log_gaussian_prob(X_arr, means, covariances)  # (n, k)
        log_prob = log_gauss + xp.log(weights + 1e-12)   # (n, k), log joint

        # logsumexp over components. The largest term becomes exp(0) = 1, so the sum is never 0.
        max_log = log_prob.max(axis=1, keepdims=True)    # (n, 1)
        log_sum = max_log + xp.log(xp.exp(log_prob - max_log).sum(axis=1, keepdims=True))
        return log_sum[:, 0], log_prob - log_sum

    def _m_step(self, X_arr: backend.xp.ndarray, log_resp: backend.xp.ndarray):
        """
        M-step: return new weights, means, covariances computed from the responsibilities.
        """
        xp = backend.xp
        n_features = X_arr.shape[1]
        k = self.n_components

        resp = xp.exp(log_resp)  # (n, k)
        # effective cluster weights
        Nk = resp.sum(axis=0) + 1e-12        # (k,)

        # weights
        weights = Nk / Nk.sum()

        # means
        means = (resp.T @ X_arr) / Nk[:, None]   # (k, d)

        # covariances
        # cov_j = (sum_i r_ij * diff_i^T diff_i) / Nk[j]
        covariances = xp.zeros((k, n_features, n_features), dtype=backend.DTYPE)
        sqrt_resp = xp.sqrt(resp).T  # (k, n)
        for block in _blocks(X_arr, k):
            weighted = X_arr[block] - means[:, None, :]    # (k, b, d)
            weighted *= sqrt_resp[:, block, None]
            covariances += weighted.transpose(0, 2, 1) @ weighted
        covariances /= Nk[:, None, None]
        # regularize
        covariances += self.reg_covar * xp.eye(n_features, dtype=backend.DTYPE)

        return weights, means, covariances

    def fit(self, X: Tensor):
        """
        Fit the mixture with EM, starting from the centers of KMeans.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        GaussianMixture
            The fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity, if n_components is below 1 or
            above the number of samples, or if the squares of the data are too large for the dtype,
            so that a parameter would be NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        X = _check_X(X)
        _check_n_clusters(self.n_components, len(X), "n_components")

        # Sums of numbers far from zero lose digits. A shift of the data shifts only the means and
        # does not change the weights, covariances and densities.
        mean = _column_mean(X)
        X = X - mean
        _check_spread(self, X ** 2, "covariances_")
        weights, means, covariances = self._init_params(X)

        lower_bound_old = -math.inf
        converged = False
        n_iter_done = self.max_iter

        for n_iter in range(1, self.max_iter + 1):
            log_density, log_resp = self._e_step(X, weights, means, covariances)
            weights, means, covariances = self._m_step(X, log_resp)

            lower_bound = float(log_density.mean())
            change = lower_bound - lower_bound_old
            lower_bound_old = lower_bound

            if abs(change) < self.tol:
                converged = True
                n_iter_done = n_iter
                break

        means = means + mean
        # Without any step lower_bound_ is still -inf. The model is then the start from KMeans.
        bound = {"lower_bound_": lower_bound_old} if self.max_iter > 0 else {}
        _check_finite_state(
            self, weights_=weights, means_=means, covariances_=covariances, **bound
        )
        self.converged_ = converged
        self.n_iter_ = n_iter_done
        self.weights_ = weights
        self.means_ = means
        self.covariances_ = covariances
        self.lower_bound_ = lower_bound_old

        return self

    def _evaluate(self, X: Tensor):
        """Check X and return the result of the E-step for the stored parameters."""
        _check_fitted(self, self.weights_)
        X = _check_X(X, self.means_.shape[1])
        return self._e_step(X, self.weights_, self.means_, self.covariances_)

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the responsibilities w_j N(x | mu_j, S_j) / p(x).

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, n_components)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return Tensor._from_result(backend.xp.exp(self._evaluate(X)[1]))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the most probable component of every sample, the lowest one in a tie.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,), int64

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return Tensor._from_result(self._evaluate(X)[1].argmax(axis=1).astype("int64"))

    def score_samples(self, X: Tensor) -> Tensor:
        """
        Return the log probability density log p(x) of every sample.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return Tensor._from_result(self._evaluate(X)[0])
