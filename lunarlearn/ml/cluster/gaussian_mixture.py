import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, ClusterMixin, _check_fitted, _check_X, _column_mean
from lunarlearn.ml.cluster.kmeans import KMeans
from lunarlearn.ml.cluster.utils import _check_n_clusters
from lunarlearn.core import Tensor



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

        log_prob = xp.empty((n_samples, k), dtype=backend.DTYPE)

        for j in range(k):
            mean = means[j]                      # (d,)
            cov = covariances[j]                # (d, d), already with reg_covar

            # log det & inverse
            sign, logdet = xp.linalg.slogdet(cov)
            if sign <= 0:
                # fallback: add larger reg and recompute
                cov = cov + self.reg_covar * xp.eye(n_features, dtype=backend.DTYPE)
                sign, logdet = xp.linalg.slogdet(cov)
                if sign <= 0:
                    # give up, set very low prob
                    log_prob[:, j] = -1e12
                    continue

            diff = X_arr - mean[None, :]        # (n, d)
            # solve cov * y = diff^T  => y^T = diff^T * cov^{-1}
            # but easier: solve for each sample in batch
            # use solve on transpose:
            sol = xp.linalg.solve(cov, diff.T).T    # (n, d)

            mahal = (diff * sol).sum(axis=1)        # (n,)

            log_norm = -0.5 * (n_features * math.log(2.0 * math.pi) + logdet)
            log_prob[:, j] = log_norm - 0.5 * mahal

        return log_prob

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
        covariances = xp.empty((k, n_features, n_features), dtype=backend.DTYPE)
        for j in range(k):
            diff = X_arr - means[j][None, :]
            # weight each sample by resp[i, j]
            # cov = (sum_i r_ij * diff_i^T diff_i) / Nk[j]
            rj = resp[:, j][:, None]  # (n, 1)
            weighted = diff * xp.sqrt(rj)  # (n, d)
            cov = (weighted.T @ weighted) / Nk[j]
            # regularize
            cov = cov + self.reg_covar * xp.eye(n_features, dtype=backend.DTYPE)
            covariances[j] = cov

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
            If X is empty, has a wrong shape, or has NaN or infinity, or if n_components is below 1
            or above the number of samples.
        RuntimeError
            If X is on another device than the active backend.
        """
        X = _check_X(X)
        _check_n_clusters(self.n_components, len(X), "n_components")

        # Sums of numbers far from zero lose digits. A shift of the data shifts only the means and
        # does not change the weights, covariances and densities.
        mean = _column_mean(X)
        X = X - mean
        weights, means, covariances = self._init_params(X)

        lower_bound_old = -math.inf
        self.converged_ = False
        self.n_iter_ = self.max_iter

        for n_iter in range(1, self.max_iter + 1):
            log_density, log_resp = self._e_step(X, weights, means, covariances)
            weights, means, covariances = self._m_step(X, log_resp)

            lower_bound = float(log_density.mean())
            change = lower_bound - lower_bound_old
            lower_bound_old = lower_bound

            if abs(change) < self.tol:
                self.converged_ = True
                self.n_iter_ = n_iter
                break

        self.weights_ = weights
        self.means_ = means + mean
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
