import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, TransformMixin, _check_finite_state, _check_fitted, _check_X, _column_mean,
)
from lunarlearn.ml.decomp.utils import _check_n_components, _fix_signs
from lunarlearn.core import Tensor



class PCA(Estimator, TransformMixin):
    """
    Principal Component Analysis via SVD.

    The components are orthogonal directions of the largest variance. With the mean mu and the SVD
    of the centered data

        X - mu = U diag(S) V^T,

    the rows of V^T are the eigenvectors of the covariance (X - mu)^T (X - mu) / (n - 1), and
    S^2 / (n - 1) are its eigenvalues, the variances along these directions. The SVD does not
    compute the covariance, because squaring would lose the digits of small components.

    Parameters
    ----------
    n_components : int | None
        Number of components to keep, at most min(n_samples, n_features).
        If None, keep all min(n_samples, n_features) components.
    whiten : bool
        If True, divide the projections by their standard deviations sqrt(explained_variance_), so
        that they have the variance 1. Defaults to False.

    Attributes
    ----------
    mean_ : array of shape (n_features,)
    components_ : array of shape (n_components_, n_features)
        Directions of unit length, sorted by decreasing variance. The weight with the largest
        absolute value in every row is positive.
    explained_variance_ : array of shape (n_components_,)
        Variances S^2 / (n_samples - 1) along the components.
    explained_variance_ratio_ : array of shape (n_components_,)
        Their shares in the variance of all features together.
    singular_values_ : array of shape (n_components_,)
    n_components_ : int
    n_features_ : int
        Number of features seen in fit.
    n_samples_ : int
        Number of training samples.

    Examples
    --------
    >>> pca = PCA(n_components=2)
    >>> Z = pca.fit_transform(X)
    >>> X_approx = pca.inverse_transform(Z)
    """

    def __init__(self, n_components: int | None = None, whiten: bool = False):
        xp = backend.xp
        self.n_components = n_components
        self.whiten = whiten

        self.mean_: xp.ndarray | None = None               # (d,)
        self.components_: xp.ndarray | None = None          # (k, d)
        self.explained_variance_: xp.ndarray | None = None  # (k,)
        self.explained_variance_ratio_: xp.ndarray | None = None  # (k,)
        self.singular_values_: xp.ndarray | None = None     # (k,)
        self.n_components_: int | None = None
        self.n_features_: int | None = None
        self.n_samples_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the mean and the components.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        PCA
            The fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity, if n_components is below 1 or
            above min(n_samples, n_features), or if the mean or the variances come out as NaN or
            infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        X = _check_X(X)
        n_samples, n_features = X.shape
        k = _check_n_components(
            self.n_components, min(n_samples, n_features), "min(n_samples, n_features)"
        )

        # center data
        mean = _column_mean(X)
        # The SVD of an infinite matrix raises LinAlgError on the CPU and gives NaN on the GPU.
        _check_finite_state(self, mean_=mean)
        X_centered = X - mean[None, :]

        # SVD: X_centered = U S V^T
        _, S, Vt = xp.linalg.svd(X_centered, full_matrices=False)

        # variance of each PC: S^2 / (n_samples - 1)
        var = (S ** 2) / max(n_samples - 1, 1)

        # Without any variance all shares are 0.
        total_var = var.sum()
        ratio = var[:k] / xp.where(total_var > 0, total_var, 1)
        components = _fix_signs(Vt[:k])                # (k, d)

        # No variance is above their sum, so a finite sum means finite variances, singular values
        # and shares.
        _check_finite_state(self, explained_variance_=total_var, components_=components)
        self.n_features_ = n_features
        self.n_samples_ = n_samples
        self.n_components_ = k
        self.mean_ = mean
        self.components_ = components
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio

        return self

    def _whitening_std(self) -> backend.xp.ndarray:
        """
        Return the standard deviations (k,) by which whitening divides, all above 0.

        A direction without variance gets a value near eps * std_max from the rounding errors of
        the SVD, where eps is the relative precision of the dtype. Anything smaller carries no
        information, so this is the lower limit. It scales with the data, unlike a fixed number,
        and the result does not depend on their unit.
        """
        xp = backend.xp
        std = xp.sqrt(self.explained_variance_)
        std = xp.maximum(std, xp.finfo(std.dtype).eps * std[0])  # std[0] is the largest
        return xp.where(std > 0, std, 1)  # constant data: 0 / 1 instead of 0 / 0

    def transform(self, X: Tensor) -> Tensor:
        """
        Project data onto the components: Z = (X - mean_) components_^T.

        With whiten=True every column is also divided by sqrt(explained_variance_), so the
        projected training data have the variance 1. Constant training data stay 0.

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
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        _check_fitted(self, self.components_)
        X_centered = _check_X(X, self.n_features_) - self.mean_[None, :]     # (n, d)

        # Project: X_centered @ components^T
        Z = X_centered @ self.components_.T          # (n, k)

        if self.whiten:
            Z = Z / self._whitening_std()[None, :]

        return Tensor._from_result(Z)

    def inverse_transform(self, Z: Tensor) -> Tensor:
        """
        Return Z components_ + mean_, after undoing the whitening.

        It restores the data exactly if all components with a nonzero variance were kept.
        Otherwise it gives the best approximation with n_components_ directions.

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
            If called before fit, or if Z or the model is on another device than the active
            backend.
        """
        _check_fitted(self, self.components_)
        Z_arr = _check_X(Z, self.n_components_)

        # Undo whitening if needed
        if self.whiten:
            Z_arr = Z_arr * self._whitening_std()[None, :]

        # Reconstruct: Z @ components + mean
        return Tensor._from_result(Z_arr @ self.components_ + self.mean_[None, :])
