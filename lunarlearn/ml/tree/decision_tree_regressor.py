import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import RegressorMixin, _check_X_y
from lunarlearn.ml.tree.base_decision_tree import BaseDecisionTree
from lunarlearn.ml.tree.utils import _check_sample_weight, _resolve_max_features


class DecisionTreeRegressor(BaseDecisionTree, RegressorMixin):
    """
    CART decision tree regressor with binary splits x[feature] <= threshold.

    A leaf predicts the mean of its targets. Every split minimizes the mean squared error of
    this prediction, i.e. the variance

        MSE = mean((y - mean(y))^2)

    of the two children, averaged with their numbers of samples (or sums of weights). The
    threshold lies halfway between two neighboring values of the feature. Ties go to the first
    feature and then to the lowest threshold. A node is split also without any gain, as long as
    its targets differ.

    Parameters
    ----------
    max_depth : int | None
        Maximum tree depth. None means unlimited.
    min_samples_split : int
        Minimum number of samples required to split an internal node. Defaults to 2.
    min_samples_leaf : int
        Minimum number of samples required to be at a leaf node. Defaults to 1.
    max_features : int | float | str | None
        Number of random features that compete in every node: an integer, a fraction in (0, 1]
        of all features, "sqrt" or "log2". If none of them can split the node, more features
        are tried. None, the default, uses all features and no random numbers. set_seed makes
        the draws reproducible.

    Attributes
    ----------
    n_features_ : int
        Number of features seen in fit.
    feature_importances_ : array of shape (n_features_,)
        Share of every feature in the decrease of the variance by all splits, weighted by
        the samples (or weights) in the node. The sum is 1, or 0 for a tree without a useful
        split. See BaseDecisionTree for the formula. The numbers describe the training data, so a
        feature with many distinct values gets some importance even if it is only noise.
    root : _TreeNode
        First node of the tree. The value of a node is the mean of its targets, a float.

    Examples
    --------
    >>> tree = DecisionTreeRegressor(min_samples_leaf=5).fit(X_train, y_train)
    >>> tree.score(X_test, y_test)
    """

    def _summarize(self, y, weights):
        """
        Return the mean of y, the weighted, centered and scaled targets (1, n), and the exponent.

        The variance E[y^2] - E[y]^2 subtracts two large numbers if y has an offset. For y near
        1e4 they are near 1e8, where neighboring float32 values differ by 8. Centered targets
        have the same variance and no offset, so all digits describe the differences.

        The targets are also divided by a power of two near the largest one. The score of a
        split has their squares, and in float32 the square of 1e25 is infinite and the square
        of 1e-25 is 0. All scores would then be equal. A common factor does not change which
        split is the best, so the unit of y does not matter. Importances add up the scores of
        different nodes, so they need the exponent of this factor.
        """
        xp = backend.xp

        def mean(values):
            return values.mean() if weights is None else (weights * values).sum() / weights.sum()

        rough = mean(y)
        centered = y - rough
        # mean(y) = m + mean(y - m) for every m. The second term is the rounding error of m.
        value = float(rough + mean(centered))
        # |centered| <= max = m * 2^exponent with 1/2 <= m < 1. Division by a power of two only
        # changes the exponents. Division by max itself would round the targets, and exact ties
        # between splits would be lost.
        _, exponent = xp.frexp(xp.abs(centered).max())
        centered = xp.ldexp(centered, -exponent)
        targets = centered if weights is None else weights * centered
        return value, targets[None, :], exponent

    def _impurity_decrease(self, score, statistic):
        """
        Return the score and the exponent of the targets.

        The targets are centered, so S = sum_i w_i (y_i - mean(y)) = 0 up to rounding. They
        were divided by 2^exponent, so the score is in the unit (2^exponent)^2 = 4^exponent.
        """
        return score, int(statistic)

    def fit(self, X: Tensor, y: Tensor, sample_weight: Tensor | None = None):
        """
        Build the tree. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
        sample_weight : Tensor, array or list of shape (n_samples,) or (n_samples, 1), optional
            Non-negative weights. A weight of 2 changes variances and means like a repeated
            sample, but min_samples_split and min_samples_leaf count it once. A sample with
            weight 0 is left out. By default all weights are equal.

        Returns
        -------
        DecisionTreeRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If X, y or sample_weight has a wrong shape, no data, or NaN or infinity, if their
            lengths differ, if weights are negative or all 0, or if max_features is wrong.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y)
        weights = _check_sample_weight(sample_weight, len(X))
        max_features = _resolve_max_features(X.shape[1], self.max_features)
        self._build_tree(X, y, weights, max_features)
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the mean of the training targets in the leaf of every sample.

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
        leaves = self._leaf_numbers(X)
        # Read the nodes now, because boosting can change the values of the leaves after fit.
        values = backend.xp.asarray([node.value for node in self._nodes], dtype=backend.DTYPE)
        return Tensor._from_result(values[leaves])
