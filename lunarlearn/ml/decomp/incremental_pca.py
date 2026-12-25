import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, TransformMixin, _check_fitted, _check_X, _column_mean
from lunarlearn.ml.decomp.utils import _check_n_components, _fix_signs
from lunarlearn.core import Tensor



class IncrementalPCA(Estimator, TransformMixin):
    """
    Incremental PCA using a running covariance estimate.

    Maintains:
    - running mean
    - running (unnormalized) covariance matrix
    and recomputes eigen-decomposition after each batch.

    A batch of m samples with the mean mu_b and the scatter C_b = (B - mu_b)^T (B - mu_b) changes
    the mean mu and the scatter C of the n samples before it to

        mu' = mu + (mu_b - mu) m / (n + m)
        C'  = C + C_b + (mu_b - mu)(mu_b - mu)^T n m / (n + m).

    This is exact, so the result does not depend on the division into batches and equals PCA of all
    samples. The memory for C, n_features^2 numbers, does not grow with the number of samples.

    The means are computed relative to the mean of the first batch, which stays fixed. For data far
    from zero, many small batches move the mean by less than half of the distance between
    neighboring float32 numbers. Added to mu itself, such steps would be lost one after another.

    Parameters
    ----------
    n_components : int | None
        Number of components to keep, at most n_features.
        If None, keep all up to min(n_features, n_samples_seen). A larger number is also reduced to
        n_samples_seen until enough samples come.

    Attributes
    ----------
    mean_ : array of shape (n_features,)
    cov_ : array of shape (n_features, n_features)
        The scatter C, i.e. the covariance times n_samples_seen_ - 1.
    n_samples_seen_ : int
    components_ : array of shape (n_components_, n_features)
        Directions of unit length, sorted by decreasing variance. The weight with the largest
        absolute value in every row is positive. None until two samples have come.
    explained_variance_ : array of shape (n_components_,)
        Variances along the components, never below 0.
    explained_variance_ratio_ : array of shape (n_components_,)
    singular_values_ : array of shape (n_components_,)
    n_components_ : int
    n_features_ : int
        Number of features, set by the first batch.

    Examples
    --------
    >>> pca = IncrementalPCA(n_components=2)
    >>> for batch in batches:
    ...     pca.partial_fit(batch)
    >>> Z = pca.transform(X)
    """

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components
        self._reset()

    def _reset(self):
        """Forget all samples."""
        xp = backend.xp
        self.mean_: xp.ndarray | None = None               # (d,)
        self.cov_: xp.ndarray | None = None                # (d, d), unnormalized sum of outer products
        self.n_samples_seen_: int = 0
        self._origin: xp.ndarray | None = None             # (d,), mean of the first batch
        self._shift: xp.ndarray | None = None              # (d,), mean_ - _origin

        self.components_: xp.ndarray | None = None          # (k, d)
        self.explained_variance_: xp.ndarray | None = None  # (k,)
        self.explained_variance_ratio_: xp.ndarray | None = None  # (k,)
        self.singular_values_: xp.ndarray | None = None     # (k,)
        self.n_components_: int | None = None
        self.n_features_: int | None = None

    def partial_fit(self, X: Tensor):
        """
        Update the PCA estimate with a new batch of samples.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples_batch, n_features) or (n_samples_batch,)
            The first batch sets the number of features.

        Returns
        -------
        IncrementalPCA
            The updated estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, another number of features than the first batch, or
            NaN or infinity, or if n_components is below 1 or above n_features. The model does not
            change.
        RuntimeError
            If X or the model is on another device than the active backend.
        """
        xp = backend.xp
        if self.mean_ is not None:
            _check_fitted(self, self.mean_)  # the first batches can be on another device
        X = _check_X(X, self.n_features_)
        n_batch, n_features = X.shape
        k = _check_n_components(self.n_components, n_features, "n_features")

        is_first = self.n_samples_seen_ == 0
        if not is_first:
            # The means are relative to the origin, so they are small and keep small changes.
            X = X - self._origin[None, :]
        mean_batch = _column_mean(X)
        Xc = X - mean_batch[None, :]
        cov_batch = Xc.T @ Xc          # unnormalized covariance sum

        if is_first:
            self.n_features_ = n_features
            self.mean_ = self._origin = mean_batch
            self._shift = xp.zeros_like(mean_batch)
            self.cov_ = cov_batch
            self.n_samples_seen_ = n_batch
        else:
            n_old = self.n_samples_seen_
            n_new = n_old + n_batch
            share = n_batch / n_new

            # The mean moves by a part of the difference. The sum n_old * mean_old would be much
            # larger than the mean itself and lose its last digits in float32.
            delta = (mean_batch - self._shift)[None, :]    # (1, d)
            self._shift = self._shift + share * delta[0]
            self.mean_ = self._origin + self._shift

            # The samples were centered with two different means. Around the common mean the old
            # ones are shifted by share * delta and the new ones by (1 - share) * delta:
            # n_old * share^2 + n_batch * (1 - share)^2 = n_old * share
            self.cov_ = self.cov_ + cov_batch + (n_old * share) * (delta.T @ delta)
            self.n_samples_seen_ = n_new

        # Recompute eigen-decomposition after each update
        n_samples = self.n_samples_seen_
        if n_samples <= 1:
            return self

        # normalized covariance is symmetric, use eigh
        eigvals, eigvecs = xp.linalg.eigh(self.cov_ / (n_samples - 1))  # ascending
        # sort descending
        order = eigvals.argsort()[::-1]
        eigvals = xp.maximum(eigvals[order], 0)  # a zero variance can be rounded below 0
        eigvecs = eigvecs[:, order]  # columns

        k = min(k, n_samples)

        self.n_components_ = k
        self.components_ = _fix_signs(eigvecs[:, :k].T)       # (k, d)
        self.explained_variance_ = eigvals[:k]
        total_var = eigvals.sum()
        if total_var > 0:
            self.explained_variance_ratio_ = eigvals[:k] / total_var
        else:
            self.explained_variance_ratio_ = xp.zeros_like(eigvals[:k])

        # singular values from eigenvalues: S = sqrt(ev * (n_samples - 1))
        self.singular_values_ = xp.sqrt(self.explained_variance_ * (n_samples - 1))

        return self

    def fit(self, X: Tensor):
        """
        Forget all previous batches and learn from X as the first one.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
            One sample is accepted, but transform needs at least two, see partial_fit.

        Returns
        -------
        IncrementalPCA
            The fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity, or if n_components is below 1
            or above n_features.
        RuntimeError
            If X is on another device than the active backend.
        """
        self._reset()
        return self.partial_fit(X)

    def _check_components(self):
        """Raise RuntimeError before fit, after a single sample, or on another device."""
        _check_fitted(self, self.mean_)
        if self.components_ is None:
            raise RuntimeError(
                "IncrementalPCA needs at least 2 samples to compute the components, but it has "
                "seen only 1. Call partial_fit with more samples."
            )

    def transform(self, X: Tensor) -> Tensor:
        """
        Project data onto the components: Z = (X - mean_) components_^T.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, n_components_)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit or after only one sample, or if X or the model is on another
            device than the active backend.
        """
        self._check_components()
        X_centered = _check_X(X, self.n_features_) - self.mean_[None, :]
        return Tensor._from_result(X_centered @ self.components_.T)          # (n, k)

    def inverse_transform(self, Z: Tensor) -> Tensor:
        """
        Return Z components_ + mean_, the data restored from their projection.

        Parameters
        ----------
        Z : Tensor, array or list of shape (n_samples, n_components_)

        Returns
        -------
        Tensor of shape (n_samples, n_features)

        Raises
        ------
        ValueError
            If Z has another number of columns than n_components_, no samples, or NaN or infinity.
        RuntimeError
            If called before fit or after only one sample, or if Z or the model is on another
            device than the active backend.
        """
        self._check_components()
        Z_arr = _check_X(Z, self.n_components_)
        return Tensor._from_result(Z_arr @ self.components_ + self.mean_[None, :])
