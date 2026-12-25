import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_fitted, _check_X, _check_X_y
from lunarlearn.core import Tensor



class LinearSVR(Estimator, RegressorMixin):
    """
    Linear Support Vector Regression (ε-SVR) with L2 regularization.

    Optimization:
        Minimize over w, b:
            L = 0.5 * reg * ||w||^2 + mean_i max(0, |f(x_i) - y_i| - eps)

    where:
        f(x_i) = w^T x_i + b

    The intercept b has no penalty. This is the objective of sklearn.svm.SVR(kernel="linear") with
    C = 1 / (n_samples * reg) and epsilon = eps, divided by C and n_samples.

    Training is done by batch gradient descent from w = 0, b = 0 with a constant step and a fixed
    number of epochs, so the result is only close to the minimum.

    Parameters
    ----------
    reg : float
        L2 regularization coefficient (lambda). Larger -> stronger regularization. Defaults to
        1e-4.
    eps : float
        Epsilon-insensitive zone around target values. Smaller errors cost nothing. It has the
        unit of y. Defaults to 0.1.
    lr : float
        Learning rate for gradient updates. It must be below 2 / reg. Defaults to 1e-2.
    n_epochs : int
        Number of passes over the full dataset. Defaults to 1000.
    fit_intercept : bool
        Whether to learn an intercept term. If False, b stays 0. Defaults to True.

    Attributes
    ----------
    coef_ : array of shape (n_features,)
        Weights w.
    intercept_ : float
        Intercept b.
    n_features_ : int

    Notes
    -----
    Gradient descent needs features of similar scale, so standardize them and also y. One epoch
    changes b by at most lr, whatever the errors are, so with the defaults b stays within
    lr * n_epochs = 10. If the best w or b is larger, use a larger lr, e.g. 0.1, or more epochs.

    Examples
    --------
    >>> model = LinearSVR(reg=0.01, lr=0.1).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        reg: float = 1e-4,
        eps: float = 0.1,
        lr: float = 1e-2,
        n_epochs: int = 1000,
        fit_intercept: bool = True,
    ):
        xp = backend.xp
        self.reg = float(reg)
        self.eps = float(eps)
        self.lr = float(lr)
        self.n_epochs = int(n_epochs)
        self.fit_intercept = bool(fit_intercept)

        self.coef_: xp.ndarray | None = None           # (d,)
        self.intercept_: float | None = None
        self.n_features_: int | None = None

    def fit(self, X: Tensor, y: Tensor):
        """
        Train the weights from zeros.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        LinearSVR
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, or if their lengths differ.
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        X_arr, y_arr = _check_X_y(X, y)
        n_samples, n_features = X_arr.shape
        reg, eps, lr = self.reg, self.eps, self.lr

        # init params
        w = xp.zeros((n_features,), dtype=backend.DTYPE)
        b = 0.0

        for _ in range(self.n_epochs):
            # predictions
            f = X_arr @ w
            if self.fit_intercept:
                f = f + b

            # errors
            e = f - y_arr   # (n,)
            abs_e = xp.abs(e)

            # mask where |e| > eps
            mask = abs_e > eps
            if not xp.any(mask):
                # only regularization gradient
                grad_w = reg * w
                grad_b = 0.0
            else:
                X_m = X_arr[mask]      # (m, d)
                e_m = e[mask]          # (m,)

                # derivative of max(0, |e| - eps) wrt f:
                # sign(e) for |e| > eps, 0 otherwise
                grad_loss_f = xp.sign(e_m)    # (m,)

                # gradient wrt w, b:
                # dL/dw = reg * w + (X_m^T @ grad_loss_f) / n
                # dL/db = grad_loss_f.sum() / n
                grad_w_loss = (X_m.T @ grad_loss_f) / float(n_samples)
                grad_b_loss = grad_loss_f.sum() / float(n_samples)

                grad_w = reg * w + grad_w_loss
                grad_b = grad_b_loss if self.fit_intercept else 0.0

            # gradient descent step
            w = w - lr * grad_w
            if self.fit_intercept:
                b = b - lr * grad_b

        self.coef_ = w
        self.intercept_ = float(b)
        self.n_features_ = n_features
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return w^T x + b.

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
        _check_fitted(self, self.coef_)
        X_arr = _check_X(X, self.n_features_)
        return Tensor._from_result(X_arr @ self.coef_ + self.intercept_)
