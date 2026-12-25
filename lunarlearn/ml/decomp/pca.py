import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, TransformMixin, _check_fitted, _check_X, _column_mean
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
        If True, scale components by 1 / sqrt(explained_variance_). Defaults to False.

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
            If X is empty, has a wrong shape, or has NaN or infinity, or if n_components is below 1
            or above min(n_samples, n_features).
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
        X_centered = X - mean[None, :]

        # SVD: X_centered = U S V^T
        _, S, Vt = xp.linalg.svd(X_centered, full_matrices=False)

        # variance of each PC: S^2 / (n_samples - 1)
        var = (S ** 2) / max(n_samples - 1, 1)

        total_var = var.sum()

        self.n_features_ = n_features
        self.n_samples_ = n_samples
        self.n_components_ = k
        self.mean_ = mean
        self.components_ = _fix_signs(Vt[:k])          # (k, d)
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        if total_var > 0:
            self.explained_variance_ratio_ = var[:k] / total_var
        else:
            self.explained_variance_ratio_ = xp.zeros_like(var[:k])

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Project data onto the components: Z = (X - mean_) components_^T.

        With whiten=True every column is also divided by sqrt(explained_variance_), so the
        projected training data have the variance 1.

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
        xp = backend.xp
        _check_fitted(self, self.components_)
        X_centered = _check_X(X, self.n_features_) - self.mean_[None, :]     # (n, d)

        # Project: X_centered @ components^T
        Z = X_centered @ self.components_.T          # (n, k)

        if self.whiten:
            # scale by 1 / sqrt(explained_variance_)
            ev = self.explained_variance_
            inv_std = 1.0 / xp.sqrt(xp.maximum(ev, 1e-12))
            Z = Z * inv_std[None, :]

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
        xp = backend.xp
        _check_fitted(self, self.components_)
        Z_arr = _check_X(Z, self.n_components_)

        # Undo whitening if needed
        if self.whiten:
            ev = self.explained_variance_
            std = xp.sqrt(xp.maximum(ev, 1e-12))
            Z_arr = Z_arr * std[None, :]

        # Reconstruct: Z @ components + mean
        return Tensor._from_result(Z_arr @ self.components_ + self.mean_[None, :])
