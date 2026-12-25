import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import ClassifierMixin, _check_X_y, _encode_labels
from lunarlearn.ml.tree.base_decision_tree import BaseDecisionTree
from lunarlearn.ml.tree.utils import _check_sample_weight, _resolve_max_features


class DecisionTreeClassifier(BaseDecisionTree, ClassifierMixin):
    """
    CART decision tree classifier with binary splits x[feature] <= threshold.

    With the share p_k of class k in a node, every split minimizes the Gini impurity

        G = 1 - sum_k p_k^2

    of the two children, averaged with their numbers of samples (or sums of weights). The
    threshold lies halfway between two neighboring values of the feature. Ties go to the first
    feature and then to the lowest threshold. A node is split also without any gain, as long as
    it has more than one class.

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
    classes_ : array of shape (n_classes,)
        Sorted distinct labels, also those whose samples all have weight 0.
    n_classes_ : int
    n_features_ : int
        Number of features seen in fit.
    feature_importances_ : array of shape (n_features_,)
        Share of every feature in the decrease of the Gini impurity by all splits, weighted by
        the samples (or weights) in the node. The sum is 1, or 0 for a tree without a useful
        split. See BaseDecisionTree for the formula. The numbers describe the training data, so a
        feature with many distinct values gets some importance even if it is only noise.
    root : _TreeNode
        First node of the tree. The value of a node holds the class shares (n_classes,).

    Examples
    --------
    >>> tree = DecisionTreeClassifier(max_depth=3).fit(X_train, y_train)
    >>> tree.score(X_test, y_test)
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
    ):
        super().__init__(max_depth, min_samples_split, min_samples_leaf, max_features)
        self.classes_ = None  # xp.ndarray shape (C,)
        self.n_classes_ = None

    def _summarize(self, y, weights):
        """Return the class shares S / W (K,), the weighted one-hot labels (K, n) and ||S||^2 / W."""
        one_hot = backend.xp.arange(self.n_classes_)[:, None] == y  # (K, 1) == (n,) -> (K, n)
        targets = one_hot.astype(backend.DTYPE)
        if weights is None:
            W = len(y)
        else:
            targets *= weights
            W = weights.sum()
        S = targets.sum(axis=1)
        shares = S / W
        return shares, targets, S @ shares

    def _impurity_decrease(self, score, statistic):
        """Subtract ||S||^2 / W. One-hot labels have no unit, so the exponent is 0."""
        return score - statistic, 0

    def fit(self, X: Tensor, y: Tensor, sample_weight: Tensor | None = None):
        """
        Build the tree. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is allowed.
        sample_weight : Tensor, array or list of shape (n_samples,) or (n_samples, 1), optional
            Non-negative weights. A weight of 2 changes impurities and class shares like a
            repeated sample, but min_samples_split and min_samples_leaf count it once. A sample
            with weight 0 is left out. By default all weights are equal.

        Returns
        -------
        DecisionTreeClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If X, y or sample_weight has a wrong shape, no data, or NaN or infinity, if their
            lengths differ, if labels are fractional, if weights are negative or all 0, or if
            max_features is wrong.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y, labels=True)
        weights = _check_sample_weight(sample_weight, len(X))
        max_features = _resolve_max_features(X.shape[1], self.max_features)
        # All arguments are checked now, so an error cannot leave the old tree with new classes.
        self.classes_, codes = _encode_labels(y)
        self.n_classes_ = len(self.classes_)
        self._build_tree(X, codes, weights, max_features)
        return self

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the class shares in the leaf of every sample.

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
        leaves = self._leaf_numbers(X)
        # Read the nodes now, because boosting can change the values of the leaves after fit.
        values = backend.xp.stack([node.value for node in self._nodes])  # (n_nodes, n_classes)
        return Tensor._from_result(values[leaves])

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the most frequent class in the leaf of every sample, the lowest one in a tie.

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
        codes = self.predict_proba(X).data.argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
