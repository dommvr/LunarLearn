import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, RegressorMixin, _check_finite_state, _check_fitted, _check_X, _check_X_y,
)
from lunarlearn.core import Tensor
from lunarlearn.ml.linear.utils import _center, _coordinate_descent



class ElasticNetRegression(Estimator, RegressorMixin):
    """
    Linear regression with a mix of L1 and L2 penalties.

    Minimizes over the weights w and the intercept b, for n samples,

        1 / (2n) ||y - X w - b||^2 + alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2).

    The L1 part sets weights of weak features to exactly 0. The L2 part shares the weight
    between correlated features.

    Parameters
    ----------
    alpha : float
        Strength of both penalties. Defaults to 1.0.
    l1_ratio : float
        Share of the L1 penalty in [0, 1]. 1 gives LassoRegression, 0 gives RidgeRegression
        with n * alpha. Defaults to 0.5.
    fit_intercept : bool
        Whether to include an intercept term. Defaults to True.
    max_iter : int
        Largest number of passes over all features. Defaults to 1000.
    tol : float
        Stop when no weight changed the predictions in one pass by more than the fraction tol
        of y: max_j |change of w_j| ||x_j|| <= tol ||y||, for X and y after centering. The
        units of X and y do not matter. Defaults to 1e-5.

    Attributes
    ----------
    coef_ : Tensor of shape (n_features,)
        Weights w.
    intercept_ : Tensor of shape ()
        Intercept b, or 0 if fit_intercept=False.

    Notes
    -----
    alpha has the same scale as in scikit-learn: the squared error is divided by 2n, so the
    same alpha suits any number of samples.

    Coordinate descent updates one weight at a time and uses the matrix X^T X of shape
    (n_features, n_features), so memory grows with the square of the number of features.
    For 10 000 features it takes 800 MB.
    """

    def __init__(self,
                 alpha: float = 1.0,
                 l1_ratio: float = 0.5,
                 fit_intercept: bool = True,
                 max_iter: int = 1000,
                 tol: float = 1e-5):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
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
            Relative increase of the squared norm of every feature: the update of a weight
            divides by (1 + eps) ||x_j||^2 plus the L2 penalty, so eps works like a tiny L2
            penalty in the unit of the feature. A column of zeros gets the weight 0.
            Defaults to 1e-12.

        Returns
        -------
        ElasticNetRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, or their lengths differ, or
            if the weights or the intercept come out as NaN or infinity.
        RuntimeError
            If X or y is on another device than the active backend.
        """
        with backend.no_grad():
            X_arr, y_arr = _check_X_y(X, y)
            X_arr, y_arr, X_mean, y_mean = _center(X_arr, y_arr, self.fit_intercept)

            # n times the objective is 1/2 ||y - X w||^2 + l1 ||w||_1 + l2/2 ||w||^2.
            l1 = len(X_arr) * self.alpha * self.l1_ratio
            l2 = len(X_arr) * self.alpha * (1 - self.l1_ratio)
            w = _coordinate_descent(X_arr, y_arr, l1, l2, self.max_iter, self.tol, eps)

            # The best intercept for these weights, see _center.
            intercept = y_mean - X_mean @ w
            _check_finite_state(self, coef_=w, intercept_=intercept)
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
