import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_X_y
from lunarlearn.ml.ensemble.utils import (
    _bootstrap_counts,
    _check_model_and_X,
    _forest_importances,
    _tree_predictions,
)
from lunarlearn.ml.tree import DecisionTreeRegressor


class RandomForestRegressor(Estimator, RegressorMixin):
    """
    Random forest: the average of regression trees that differ by chance.

    The prediction is the mean of the predictions h_m of M trees,

        y(x) = 1/M sum_m h_m(x).

    Averaging reduces the variance of deep trees, see RandomForestClassifier. The trees differ,
    because every tree gets n samples drawn with replacement from the n training samples (a
    bootstrap sample). With max_features also the features that compete in a split are random.

    The numbers of draws are passed to a tree as sample_weight, together with all rows of X. So
    min_samples_split and min_samples_leaf count different samples, not their repetitions.

    Parameters
    ----------
    n_estimators : int
        Number of trees M. Defaults to 100.
    max_depth : int | None
        Maximum depth of each tree. None, the default, means unlimited.
    min_samples_split : int
        Minimum number of different samples required to split an internal node. Defaults to 2.
    min_samples_leaf : int
        Minimum number of different samples required to be at a leaf node. Defaults to 1.
    max_features : int | float | str | None
        Number of random features that compete in every split: an integer, a fraction in (0, 1]
        of all features, "sqrt" or "log2". 1.0, the default, and None use all features.
    bootstrap : bool
        Whether every tree gets a bootstrap sample. If False, every tree gets all samples once.
        Defaults to True.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
    feature_importances_ : array of shape (n_features,)
        Mean of the importances of the trees that have a split, divided by its sum, so the
        sum is 1. All values are 0 if no tree has a useful split.

    Notes
    -----
    set_seed makes the model reproducible. The bootstrap samples come from the generator of the
    active device, so the same seed gives other trees on the CPU than on the GPU.

    Examples
    --------
    >>> forest = RandomForestRegressor(n_estimators=50, max_features=0.5).fit(X_train, y_train)
    >>> forest.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap

        self.estimators_: list[DecisionTreeRegressor] | None = None
        self.feature_importances_ = None  # xp.ndarray shape (d,)

    def fit(self, X: Tensor, y: Tensor):
        """
        Build the trees. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        RandomForestRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            or if n_estimators or max_features is wrong.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y)

        estimators = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
            )
            counts = _bootstrap_counts(len(X)) if self.bootstrap else None
            estimators.append(tree.fit(X, y, sample_weight=counts))

        # A leaf is a weighted mean, so this bounds every prediction.
        self._max_target = float(backend.xp.abs(y).max())
        self.estimators_ = estimators
        self.feature_importances_ = _forest_importances(estimators)
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the mean prediction of the trees.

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
        # A common power of two leaves room for the sum without changing
        # the order or precision of ordinary predictions.
        count = len(self.estimators_)
        divisor = 1 << count.bit_length()
        limit = backend.xp.finfo(backend.DTYPE).max / divisor
        large = self._max_target > limit
        total = backend.xp.zeros(len(X), dtype=backend.DTYPE)
        for prediction in _tree_predictions(self.estimators_, X):
            total += prediction / divisor if large else prediction
        average = total / count
        return Tensor._from_result(average * divisor if large else average)
