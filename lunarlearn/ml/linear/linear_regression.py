import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, RegressorMixin, _check_finite_state, _check_fitted, _check_X, _check_X_y,
)
from lunarlearn.core import Tensor
from lunarlearn.ml.linear.utils import _center, _diagonal_penalty, _scale_tiny_columns



class LinearRegression(Estimator, RegressorMixin):
    """
    Ordinary least squares linear regression.

    Minimizes ||y - X w - b||^2 over the weights w and the intercept b. The weights solve the
    normal equations

        X^T X w = X^T y

    for centered X and y, and then b = mean(y) - mean(X) w.

    Parameters
    ----------
    fit_intercept : bool
        Whether to include an intercept term. Defaults to True.

    Attributes
    ----------
    coef_ : Tensor of shape (n_features,)
        Weights w.
    intercept_ : Tensor of shape ()
        Intercept b, or 0 if fit_intercept=False.

    Notes
    -----
    X^T X contains squares, so the normal equations are more sensitive to rounding than the
    data. With an intercept, X and y are centered first, and large means of the features do no
    harm. With fit_intercept=False centering would change the model. In float32 the weights are
    then inaccurate if the means of the features are much larger than their standard deviations.
    In this case fit an intercept, center the data yourself or use set_dtype("float64").
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_: Tensor | None = None
        self.intercept_: Tensor | None = None

    def fit(self, X: Tensor, y: Tensor, eps: float = 1e-12):
        """
        Compute the weights and the intercept.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
        eps : float
            Smallest penalty of a weight, relative to the squared norm ||x_j||^2 of its
            feature after centering. Linearly dependent columns would otherwise give a singular
            matrix. It is at least 10 times the machine epsilon of the dtype, because a smaller
            penalty is lost in rounding: about 1.2e-6 in float32. Defaults to 1e-12.

        Returns
        -------
        LinearRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, or their lengths differ, or
            if the weights or the intercept come out as NaN or infinity.
        RuntimeError
            If X or y is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr, y_arr = _check_X_y(X, y)
            X_arr, y_arr, X_mean, y_mean = _center(X_arr, y_arr, self.fit_intercept)

            X_arr, factors = _scale_tiny_columns(X_arr)

            # Closed form: w = (X^T X)^-1 X^T y
            XtX = X_arr.T @ X_arr
            Xty = X_arr.T @ y_arr

            # Add tiny regularization to avoid singular matrix issues
            XtX = XtX + xp.diag(_diagonal_penalty(XtX, 0.0, eps))

            w = xp.linalg.solve(XtX, Xty) * factors

            # The best intercept for these weights, see _center.
            intercept = y_mean - X_mean @ w
            # Infinite squares can also give finite, but wrong weights: x^T y / inf = 0.
            _check_finite_state(self, coef_=w, intercept_=intercept, XtX=XtX)
            self.coef_ = Tensor._from_result(w)
            self.intercept_ = Tensor._from_result(intercept)

        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return X @ coef_ + intercept_.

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
        with backend.no_grad():
            _check_fitted(self, self.coef_)
            X_arr = _check_X(X, self.coef_.shape[0])
            return Tensor._from_result(X_arr @ self.coef_.data + self.intercept_.data)
