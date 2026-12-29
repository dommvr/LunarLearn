import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_X_y, _mean_scale
from lunarlearn.ml.ensemble.utils import (
    _check_model_and_X,
    _gradient_boosting_importances,
    _tree_predictions,
)
from lunarlearn.ml.tree import DecisionTreeRegressor


class GradientBoostingRegressor(Estimator, RegressorMixin):
    """
    Gradient boosting for regression with squared loss (Friedman, 2001).

    The model is a sum of small regression trees h_m. Every tree corrects the errors of the sum
    before it:

        F_0(x) = mean(y)
        for m = 1, ..., M:
            r_i = y_i - F_{m-1}(x_i)
            fit the tree h_m to (X, r)
            F_m(x) = F_{m-1}(x) + learning_rate * h_m(x)

    The residual r_i is the negative gradient of the loss (y_i - F)^2 / 2 with respect to F, so
    boosting is gradient descent on the predictions, and a tree extends every step to new points.
    The mean residual in a leaf is also the best constant step there, so the leaves of the tree
    need no change. Nothing is random.

    Parameters
    ----------
    n_estimators : int
        Number of trees M. Defaults to 100.
    learning_rate : float
        Factor of every tree. Smaller values need more trees, but often generalize better.
        Defaults to 0.1.
    max_depth : int | None
        Maximum depth of each tree. None means unlimited. Defaults to 3.
    min_samples_split : int
        Minimum number of samples required to split an internal node. Defaults to 2.
    min_samples_leaf : int
        Minimum number of samples required to be at a leaf node. Defaults to 1.

    Attributes
    ----------
    init_ : float
        First prediction F_0, the mean of y.
    estimators_ : list of DecisionTreeRegressor
    feature_importances_ : array of shape (n_features,)
        Decrease of the variance of the residuals by the splits of every feature, averaged
        over the trees and divided by its sum. Later trees explain smaller residuals and count
        less. The sum is 1, or 0 if no tree has a useful split.

    Examples
    --------
    >>> model = GradientBoostingRegressor(n_estimators=200).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.init_: float | None = None
        self.estimators_: list[DecisionTreeRegressor] | None = None
        self.feature_importances_ = None  # xp.ndarray shape (d,)

    def fit(self, X: Tensor, y: Tensor):
        """
        Build the trees one after another. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        GradientBoostingRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if n_estimators <= 0, or if boosting produces nonfinite residuals.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y)

        # Even a finite initial prediction can have an overflowing sum.
        scale = _mean_scale(y)
        scaled = y / scale
        initial = scaled.mean()
        # Correct the rounding error near the upper limit before restoring units.
        if float(scale) != 1:
            initial += (scaled - initial).mean()
        init = float(initial * scale)
        F = backend.xp.full_like(y, init)  # predictions of the training samples

        divergence = (
            f"Boosting produced nonfinite residuals with learning_rate={self.learning_rate}. "
            "Reduce the step size or scale the targets."
        )
        estimators = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            residual = y - F
            try:
                tree.fit(X, residual)
            except ValueError as exc:
                # The tree already checks its targets. Read the device again
                # only on failure to distinguish divergence from a bad option.
                if not backend.xp.isfinite(residual).all():
                    raise ValueError(divergence) from exc
                raise
            F += self.learning_rate * tree.predict(X).data
            estimators.append(tree)

        # No next tree will validate the final update.
        if not backend.xp.isfinite(y - F).all():
            raise ValueError(divergence)
        self.init_ = init
        self.estimators_ = estimators
        self.feature_importances_ = _gradient_boosting_importances(estimators)
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return F(x) = init_ + learning_rate * sum_m h_m(x).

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
        X = _check_model_and_X(self, X)
        F = backend.xp.full(len(X), self.init_, dtype=backend.DTYPE)
        for step in _tree_predictions(self.estimators_, X):
            F += self.learning_rate * step
        return Tensor._from_result(F)
