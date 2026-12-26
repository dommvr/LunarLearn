import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_X_y
from lunarlearn.ml.ensemble.utils import (
    _check_model_and_X,
    _tree_predictions,
    _weighted_importances,
)
from lunarlearn.ml.tree import DecisionTreeRegressor


class AdaBoostRegressor(Estimator, RegressorMixin):
    """
    AdaBoost for regression, the algorithm AdaBoost.R2 (Drucker, 1997) with the linear loss.

    Every tree is fitted to samples drawn with replacement. Samples with large errors are drawn
    more often for the next tree:

        w_i = 1/n
        for m = 1, ..., M:
            draw n samples with the probabilities w and fit the tree h_m to them
            L_i = |y_i - h_m(x_i)| / max_j |y_j - h_m(x_j)|         (loss in [0, 1])
            e_m = sum_i w_i L_i                                     (mean loss)
            beta_m = e_m / (1 - e_m)
            alpha_m = learning_rate * log(1 / beta_m)               (weight of the tree)
            w_i = w_i * beta_m^((1 - L_i) * learning_rate), then divide w by its sum

    A good tree has a small beta < 1, so a sample with a small loss becomes much less likely,
    while the sample with the largest loss (L = 1) keeps its weight.

    The prediction is the weighted median of the trees: the smallest h_m(x) such that the trees
    with this or a lower prediction have at least half of the sum of all alpha. Unlike the mean,
    it ignores how far away the predictions of a few bad trees are. Training ends early

    - before a tree with e_m >= 1/2, which is not added, because its weight would not be
      positive. If it is the first tree, it stays with the weight 1, since a model needs a tree.
    - after a tree without any error. Its weight would be infinite, so it is set to 1.

    Parameters
    ----------
    n_estimators : int
        Maximum number of trees M. Defaults to 50.
    learning_rate : float
        Factor of the tree weights and of the exponent of beta. Smaller values change the sample
        weights less. Defaults to 1.0.
    max_depth : int
        Maximum depth of each tree. Defaults to 3.
    eps : float
        Smallest mean loss used in the formula of beta, so that log(1 / beta) is limited.
        Defaults to 1e-12.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The trees, at most n_estimators.
    estimator_weights_ : array of shape (len(estimators_),)
        The weights alpha.
    feature_importances_ : array of shape (n_features,)
        Mean of the importances of the trees, weighted by estimator_weights_. The sum is 1 if
        every tree has a useful split.

    Notes
    -----
    set_seed makes the model reproducible. The samples are drawn by the generator of the active
    device, so the same seed gives other trees on the CPU than on the GPU.

    Examples
    --------
    >>> model = AdaBoostRegressor(n_estimators=100).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        max_depth: int = 3,
        eps: float = 1e-12,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.eps = eps

        self.estimators_: list[DecisionTreeRegressor] | None = None
        self.estimator_weights_ = None  # xp.ndarray shape (M,)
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
        AdaBoostRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            or if n_estimators <= 0.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y)

        xp = backend.xp
        n_samples = len(X)
        w = xp.full(n_samples, 1 / n_samples, dtype=backend.DTYPE)
        estimators, tree_weights = [], []
        for _ in range(self.n_estimators):
            rows = xp.random.choice(n_samples, size=n_samples, replace=True, p=w)
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X[rows], y[rows])

            # A weight can round to 0 after many rounds. Such a sample is never drawn again, so
            # it must not decide about the largest error either.
            errors = xp.where(w > 0, xp.abs(y - tree.predict(X).data), 0)  # (n,)
            sums = [errors.max(), (w * errors).sum(dtype=xp.float64), w.sum(dtype=xp.float64)]
            # One read from the GPU instead of three.
            largest, weighted, total = xp.stack([s.astype(xp.float64) for s in sums]).tolist()
            if largest == 0:
                estimators.append(tree)
                tree_weights.append(1.0)
                break
            mean_loss = weighted / total / largest
            if mean_loss >= 0.5:
                if not estimators:
                    estimators.append(tree)
                    tree_weights.append(1.0)
                break
            mean_loss = max(mean_loss, self.eps)
            beta = mean_loss / (1 - mean_loss)
            estimators.append(tree)
            tree_weights.append(self.learning_rate * math.log(1 / beta))

            w = w * beta ** ((1 - errors / largest) * self.learning_rate)
            w /= w.sum()

        self.estimators_ = estimators
        self.estimator_weights_ = xp.asarray(tree_weights, dtype=backend.DTYPE)
        self.feature_importances_ = _weighted_importances(estimators, tree_weights)
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the weighted median of the predictions of the trees.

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
        xp = backend.xp
        predictions = xp.stack(list(_tree_predictions(self.estimators_, X)), axis=1)
        order = predictions.argsort(axis=1)  # (n, M)
        # Sum of the weights of the trees up to each position in the sorted row.
        reached = xp.cumsum(self.estimator_weights_[order], axis=1)
        # argmax returns the first True, the lowest prediction that reaches half of the sum.
        middle = (reached >= 0.5 * reached[:, -1:]).argmax(axis=1)  # (n,)
        rows = xp.arange(len(X))
        return Tensor._from_result(predictions[rows, order[rows, middle]])
