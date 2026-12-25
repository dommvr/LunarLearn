import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_fitted, _check_X, _check_X_y, _encode_labels,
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

    def _fit_binary_ovr(
        self,
        X_arr: backend.xp.ndarray,
        y_bin: backend.xp.ndarray,
    ) -> tuple[backend.xp.ndarray, float]:
        """
        Fit a binary linear SVM for y_bin ∈ {+1, -1} using batch gradient descent.

        Returns
        -------
        w : xp.ndarray, shape (d,)
        b : float
        """
        xp = backend.xp
        n_samples, n_features = X_arr.shape
        reg = self.reg
        lr = self.lr

        # initialize
        w = xp.zeros((n_features,), dtype=backend.DTYPE)
        b = 0.0

        # ensure y_bin is float +-1
        yb = y_bin.astype(backend.DTYPE, copy=False)

        for _ in range(self.n_epochs):
            # scores: (n,)
            scores = X_arr @ w
            if self.fit_intercept:
                scores = scores + b

            # margins: y_i * f(x_i)
            margins = yb * scores  # (n,)

            # hinge loss active where margin < 1
            mask = margins < 1.0
            if not xp.any(mask):
                # only regularization gradient
                grad_w = reg * w
                grad_b = 0.0
            else:
                X_m = X_arr[mask]        # (m, d)
                y_m = yb[mask]           # (m,)
                # gradient of mean hinge term: -1/n * sum_{margin<1} y_i x_i
                grad_hinge_w = -(X_m.T @ y_m) / float(n_samples)
                grad_hinge_b = -y_m.sum() / float(n_samples)

                grad_w = reg * w + grad_hinge_w
                grad_b = grad_hinge_b if self.fit_intercept else 0.0

            # gradient descent update
            w = w - lr * grad_w
            if self.fit_intercept:
                b = b - lr * grad_b

        return w, float(b)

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
            if labels are fractional, or if there is only one class.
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
        positives = [1] if n_classes == 2 else range(n_classes)
        coef, intercept = [], []
        for c in positives:
            w, b = self._fit_binary_ovr(X_arr, xp.where(codes == c, 1.0, -1.0))
            coef.append(w)
            intercept.append(b)

        self.coef_ = xp.stack(coef)                                   # (C, d) or (1, d)
        self.intercept_ = xp.asarray(intercept, dtype=backend.DTYPE)  # (C,) or (1,)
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
