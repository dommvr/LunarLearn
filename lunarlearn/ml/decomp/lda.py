import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, TransformMixin, _check_finite_state, _check_fitted, _check_X,
    _check_X_y, _column_mean, _encode_labels,
)
from lunarlearn.ml.decomp.utils import _check_n_components
from lunarlearn.ml.naive_bayes.utils import _class_members, _posterior
from lunarlearn.core import Tensor
from lunarlearn.utils.linalg import _eigh



class LDA(Estimator, ClassifierMixin, TransformMixin):
    """
    Linear Discriminant Analysis (Fisher LDA / Gaussian discriminant).

    - Supervised dimensionality reduction:
        transform(X) projects onto up to min(n_classes - 1, n_features) directions.
    - Classifier:
        assumes Gaussian class-conditional distributions
        with shared covariance, builds linear decision boundaries.

    With the class means mu_k and the covariance S within the classes, Bayes' theorem gives

        log P(k | x) = x^T S^-1 mu_k - 1/2 mu_k^T S^-1 mu_k + log P(k) + const(x).

    The projection maximizes the variance between the classes relative to the variance within them.
    Its directions v solve S_b v = lambda S v, where S_b is the scatter of the class means.

    Parameters
    ----------
    n_components : int | None
        Number of components to keep, at most min(n_classes - 1, n_features).
        If None, keep all of them.
    reg_cov : float
        Number added to the diagonal of the covariance. Defaults to 1e-6. It has the unit of the
        squared features, so it is not small for data in small units: if the variances are near
        1e-6 or below, scale the data, e.g. with StandardScaler, or use a smaller reg_cov.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    priors_ : array of shape (n_classes,)
        P(k), the share of the class in y.
    means_ : array of shape (n_classes, n_features)
    mean_ : array of shape (n_features,)
        Mean of all samples.
    cov_ : array of shape (n_features, n_features)
        Covariance within the classes, sum_i (x_i - mu_k(i))(x_i - mu_k(i))^T / n + reg_cov I.
    coef_ : array of shape (n_classes, n_features)
    intercept_ : array of shape (n_classes,)
        X @ coef_.T + intercept_ is log P(k | x) up to a number that is the same for all classes.
    scalings_ : array of shape (n_features, n_components_)
        Directions of the projection. Projected classes have the unit covariance on average.
    explained_variance_ratio_ : array of shape (n_components_,)
        Share of every direction in the variance between the classes.
    n_components_ : int

    Notes
    -----
    Without variance within the classes, S has no inverse. This happens for a constant feature, for
    a feature that is a linear combination of others, and for fewer than n_features + n_classes
    samples. LDA ignores such directions, like solver="svd" in scikit-learn. A difference between
    the classes that lies only in these directions is then lost. With reg_cov > 0 it is kept,
    unless reg_cov is lost in the rounding errors of the variances.

    The covariance is divided by n_samples, as in scikit-learn. This is the maximum likelihood
    estimate. The unbiased estimate divides by n_samples - n_classes, because the class means come
    from the same data. It is n / (n - K) times larger, which would scale the projection by
    sqrt((n - K) / n) and bring the probabilities a little closer to the priors. For many samples
    both are the same.

    Examples
    --------
    >>> lda = LDA(n_components=2).fit(X, y)
    >>> lda.predict(X_new)
    >>> Z = lda.transform(X_new)
    """

    def __init__(self, n_components: int | None = None, reg_cov: float = 1e-6):
        xp = backend.xp
        self.n_components = n_components
        self.reg_cov = reg_cov

        self.classes_: xp.ndarray | None = None          # (C,)
        self.priors_: xp.ndarray | None = None           # (C,)
        self.means_: xp.ndarray | None = None            # (C, d)
        self.cov_: xp.ndarray | None = None              # (d, d)
        self.coef_: xp.ndarray | None = None             # (C, d)
        self.intercept_: xp.ndarray | None = None        # (C,)
        self._centered_intercept: xp.ndarray | None = None  # (C,), for X - mean_

        self.scalings_: xp.ndarray | None = None         # (d, m)
        self.explained_variance_ratio_: xp.ndarray | None = None  # (m,)
        self.n_components_: int | None = None
        self.mean_: xp.ndarray | None = None             # overall mean, (d,)

    def fit(self, X: Tensor, y: Tensor):
        """
        Compute the class statistics, the classifier and the projection.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels of at least two classes, also negative or with gaps.

        Returns
        -------
        LDA
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ, if
            labels are fractional or y has only one class, if n_components is below 1 or above
            min(n_classes - 1, n_features), or if the statistics or the weights come out as NaN or
            infinity.
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        X, y = _check_X_y(X, y, labels=True)
        classes, y_enc = _encode_labels(y)

        n_samples, n_features = X.shape
        n_classes = len(classes)

        if n_classes < 2:
            raise ValueError(f"LDA requires at least two classes, got only {classes[0].item()}.")
        # The scatter between K classes has the rank K - 1 at most, because the weighted sum of the
        # class means minus the overall mean is 0.
        m = _check_n_components(
            self.n_components, min(n_classes - 1, n_features), "min(n_classes - 1, n_features)"
        )

        # class counts and priors
        members, class_counts = _class_members(y_enc, n_classes)
        priors = class_counts / n_samples

        # All sums below use centered data. For numbers far from zero they would lose digits.
        mean = _column_mean(X)
        X = X - mean

        # class means of the centered data, all sums in one matrix product
        means = members.T @ X / class_counts[:, None]   # (C, n) @ (n, d) -> (C, d)

        # pooled within-class covariance (unnormalized)
        # Every sample minus the mean of its own class. One product then adds all classes.
        diff = X - means[y_enc]          # (n, d)
        cov = diff.T @ diff

        # maximum likelihood estimate, regularized
        cov = cov / n_samples + self.reg_cov * xp.eye(n_features, dtype=backend.DTYPE)

        # eigh of an infinite matrix raises LinAlgError on the CPU and gives NaN on the GPU.
        _check_finite_state(self, cov_=cov)

        # classifier parameters (Gaussian with shared covariance) for the centered data
        # w_c = Σ^{-1} μ_c,  b_c = -0.5 μ_c^T Σ^{-1} μ_c + log π_c,  and Σ^{-1} = F F^T
        F = self._whitening(cov)                # (d, d)
        whitened_means = means @ F              # (C, d)
        W = whitened_means @ F.T                # (C, d)
        b = -0.5 * (whitened_means ** 2).sum(axis=1) + xp.log(priors)

        # now compute LDA projection directions via generalized eigenproblem
        # between-class scatter: Sb = sum_c n_c (μ_c - μ)(μ_c - μ)^T
        # The mean of the centered data is 0 only up to rounding.
        # In the whitened data x^T F the covariance within the classes is I, and Sb becomes F^T Sb F.
        mean_diff = whitened_means - priors @ whitened_means    # (C, d)
        Sb_tilde = (class_counts[:, None] * mean_diff).T @ mean_diff

        # (x - μ) @ w_c + b_c = x @ w_c + (b_c - μ @ w_c)
        intercept = b - W @ mean
        # The covariance can be finite and the squares of the whitened means not. As above, this
        # check has to come before eigh. For finite input the results below are finite too.
        _check_finite_state(self, coef_=W, intercept_=intercept, Sb_tilde=Sb_tilde)

        # symmetric, use eigh
        eigvals, eigvecs = _eigh(Sb_tilde)  # ascending
        order = eigvals.argsort()[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # projection in original space: scalings = F * eigenvectors
        scalings = F @ eigvecs[:, :m]   # (d, m)

        # variance explained by each discriminant direction ~ eigenvalues
        # normalized to sum to 1 over the first C - 1, the others are 0 up to rounding
        ev_pos = xp.maximum(eigvals[:n_classes - 1], 0.0)
        total_ev = ev_pos.sum()
        ratio = ev_pos[:m] / xp.where(total_ev > 0, total_ev, 1)

        self.classes_ = classes
        self.priors_ = priors
        self.mean_ = mean
        self.means_ = mean + means
        self.cov_ = cov
        self.coef_ = W
        self.intercept_ = intercept
        self._centered_intercept = b
        self.scalings_ = scalings
        self.explained_variance_ratio_ = ratio
        self.n_components_ = m

        return self

    @staticmethod
    def _whitening(cov: backend.xp.ndarray) -> backend.xp.ndarray:
        """
        Return F of shape (d, d) with F F^T = cov^-1, which ignores directions without variance.

        With the standard deviations D of the features, cov = D R D, where R has ones on the
        diagonal. The eigenvalues of R = Q diag(λ) Q^T give

            F = D^-1 Q diag(1 / sqrt(λ)),    F^T cov F = I.

        A zero eigenvalue is computed as a number up to about d * eps * λ_max, where eps is the
        relative precision of the dtype. Its inverse would be huge and random, so all eigenvalues
        up to this limit get 0 instead of 1 / sqrt(λ).

        The eigenvalues of cov itself would not do. If one feature varies 1e4 times more than
        another, their variances differ 1e8 times, and in float32 the limit would also remove the
        second feature. In R all features have the variance 1.
        """
        xp = backend.xp
        std = xp.sqrt(xp.diagonal(cov))
        std = xp.where(std > 0, std, 1)  # (d,), a constant feature has a zero row in R
        eigvals, Q = _eigh(cov / std[:, None] / std)  # ascending
        kept = eigvals > len(cov) * xp.finfo(cov.dtype).eps * eigvals[-1]
        inv_sqrt = xp.where(kept, 1 / xp.sqrt(xp.where(kept, eigvals, 1)), 0)
        return Q * inv_sqrt / std[:, None]

    def _center(self, X: Tensor) -> backend.xp.ndarray:
        """Check X and return X - mean_."""
        _check_fitted(self, self.mean_)
        return _check_X(X, len(self.mean_)) - self.mean_[None, :]

    def _decision_function(self, X: Tensor) -> backend.xp.ndarray:
        """
        Compute linear discriminant scores (n, C), log P(k | x) up to a constant of the sample.

        They are equal to X @ coef_.T + intercept_. For data near 1e4 both terms are near 1e8, where
        neighboring float32 numbers differ by 8, more than the scores of two classes. So the
        scores use centered data and the intercept for them.
        """
        return self._center(X) @ self.coef_.T + self._centered_intercept[None, :]

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the probabilities P(k | x).

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, n_classes)
            Column k belongs to classes_[k].

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return _posterior(self._decision_function(X))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the most probable class of every sample, the lowest one in a tie.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,)
            Labels in the dtype of classes_.

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return Tensor._from_result(self.classes_[self._decision_function(X).argmax(axis=1)])

    def transform(self, X: Tensor) -> Tensor:
        """
        Project data onto LDA components (discriminant directions): (X - mean_) scalings_.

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
        return Tensor._from_result(self._center(X) @ self.scalings_)           # (n, m)
