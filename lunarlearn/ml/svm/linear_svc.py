import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_finite_state, _check_fitted, _check_X, _check_X_y,
    _encode_labels,
)
from lunarlearn.core import Tensor



class LinearSVC(Estimator, ClassifierMixin):
    """
    Linear Support Vector Classifier (multi-class via one-vs-rest).

    Optimization:
        Minimize over w, b (per class):
            L = 0.5 * reg * ||w||^2 + mean_i max(0, 1 - y_i * (w^T x_i + b))

    where y_i ∈ {+1, -1} for each one-vs-rest problem. The intercept b has no penalty. This is the
    objective of sklearn.svm.SVC(kernel="linear") with C = 1 / (n_samples * reg), divided by C and
    n_samples.

    Training is done by batch gradient descent from w = 0, b = 0 with a constant step and a fixed
    number of epochs, so the result is only close to the minimum.

    Parameters
    ----------
    reg : float
        L2 regularization coefficient (lambda). Larger -> stronger regularization. Defaults to
        1e-4.
    lr : float
        Learning rate for gradient updates. It must be below 2 / reg. Defaults to 1e-2.
    n_epochs : int
        Number of passes over the full dataset. Defaults to 1000.
    fit_intercept : bool
        Whether to learn an intercept term. If False, b stays 0. Defaults to True.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    coef_ : array of shape (1, n_features) or (n_classes, n_features)
        Weights w. Two classes need only one row, with y_i = 1 for classes_[1]. For more classes
        row k separates classes_[k] from the rest.
    intercept_ : array of shape (1,) or (n_classes,)
        Intercepts b.
    n_features_ : int

    Notes
    -----
    Gradient descent needs features of similar scale, so standardize them first. The step has a
    length of at most about lr times the size of the features. With a small reg the best w is long,
    and the default lr and n_epochs can end far from it. Then use a larger lr, e.g. 0.1, or more
    epochs.

    Examples
    --------
    >>> model = LinearSVC(reg=0.01, lr=0.1).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        reg: float = 1e-4,
        lr: float = 1e-2,
        n_epochs: int = 1000,
        fit_intercept: bool = True,
    ):
        xp = backend.xp
        self.reg = float(reg)
        self.lr = float(lr)
        self.n_epochs = int(n_epochs)
        self.fit_intercept = bool(fit_intercept)

        self.classes_: xp.ndarray | None = None        # (C,)
        self.coef_: xp.ndarray | None = None           # (C, d)
        self.intercept_: xp.ndarray | None = None      # (C,)
        self.n_features_: int | None = None

    def _gradient_descent(self, X, S):
        """
        Train K independent binary classifiers at the same time.

        The gradient of the objective of classifier k is

            dL/dw_k = reg w_k - 1/n sum_i a_ik x_i,   dL/db_k = -1/n sum_i a_ik,

        where a_ik = s_ik if the margin s_ik (w_k^T x_i + b_k) is below 1, and 0 otherwise.

        Parameters
        ----------
        X : array of shape (n, d)
        S : array of shape (n, K)
            Column k holds the labels +1 and -1 of classifier k, in the backend dtype.

        Returns
        -------
        W : array of shape (d, K)
        b : array of shape (K,)
        """
        xp = backend.xp
        n_samples, n_features = X.shape
        W = xp.zeros((n_features, S.shape[1]), dtype=backend.DTYPE)
        b = xp.zeros((S.shape[1],), dtype=backend.DTYPE)

        for _ in range(self.n_epochs):
            margins = S * (X @ W + b)  # (n, K)
            # Multiplying by the mask gives the same sums as selecting the rows with a margin
            # below 1. It copies no rows, and the GPU never waits for the number of such rows.
            active = S * (margins < 1)  # (n, K)

            W -= self.lr * (self.reg * W - X.T @ active / n_samples)
            if self.fit_intercept:
                b += self.lr * active.sum(axis=0) / n_samples

        return W, b

    def fit(self, X: Tensor, y: Tensor):
        """
        Train the weights from zeros.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels of at least two classes, also negative or with gaps.

        Returns
        -------
        LinearSVC
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, if there is only one class, or if the training diverges, so
            that the weights or the scores of the training data become NaN or infinity.
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        X_arr, y_arr = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y_arr)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError(f"LinearSVC requires at least two classes, got {n_classes}.")

        # For two classes one classifier is enough, +1 for classes_[1] and -1 for classes_[0].
        positives = xp.arange(1, 2) if n_classes == 2 else xp.arange(n_classes)
        S = xp.where(codes[:, None] == positives, 1, -1).astype(backend.DTYPE)  # (n, C) or (n, 1)
        W, b = self._gradient_descent(X_arr, S)
        # Weights near 1e20 are finite, but for features near 1e20 the scores are not. A margin NaN
        # fails the test margins < 1, so its sample gave no gradient, and the weights are wrong.
        _check_finite_state(self, coef_=W, intercept_=b, decision_function=X_arr @ W + b)

        self.coef_ = W.T.copy()  # (C, d) or (1, d)
        self.intercept_ = b      # (C,) or (1,)
        self.classes_ = classes
        self.n_features_ = X_arr.shape[1]
        return self

    def decision_function(self, X: Tensor) -> Tensor:
        """
        Compute the decision scores w^T x + b.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,) for two classes or (n_samples, n_classes) for more
            For two classes a score above 0 means classes_[1]. Otherwise column k belongs to
            classes_[k].

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        _check_fitted(self, self.coef_)
        X_arr = _check_X(X, self.n_features_)
        scores = X_arr @ self.coef_.T + self.intercept_  # (n, C) or (n, 1)
        if scores.shape[1] == 1:
            scores = scores.reshape(-1)
        return Tensor._from_result(scores)

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the class with the largest score, the lowest one in a tie.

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
        scores = self.decision_function(X).data
        codes = (scores > 0).astype("int64") if scores.ndim == 1 else scores.argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
