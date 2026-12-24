from abc import abstractmethod

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, _check_fitted, _check_X
from lunarlearn.ml.tree.utils import (
    _check_sample_weight, _left_and_right_sums, _resolve_max_features, _threshold_between,
    _TreeNode,
)


class BaseDecisionTree(Estimator):
    """
    Base class of CART decision trees: building the tree and finding the leaf of a sample.

    Both trees choose splits with the same formula. Every sample i has a weight w_i (1 by
    default) and a target vector t_i of length K: the one-hot class in the classifier (K is the
    number of classes) and y_i - mean(y) in the regressor (K = 1). Let W = sum w_i and
    S = sum w_i t_i in a node. Its impurity is the variance of the targets,

        sum_i w_i ||t_i||^2 / W - ||S / W||^2,

    which equals the Gini impurity 1 - sum_k p_k^2 for one-hot targets, because ||t_i|| = 1
    and S / W = p. The best split minimizes the impurity of the children weighted by W_left
    and W_right. The first term gives the same sum for every split, so it is enough to maximize

        score = ||S_left||^2 / W_left + ||S_right||^2 / W_right.

    Ties go to the first feature and then to the lowest threshold.

    Subclasses implement _summarize. The parameters are described there too.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features

        self.root: _TreeNode | None = None
        self.n_features_: int | None = None
        self._threshold = None  # thresholds of all nodes, xp.ndarray

    @abstractmethod
    def _summarize(self, y, weights):
        """
        Return the value of a node and the targets of its samples.

        Parameters
        ----------
        y : array of shape (n,)
        weights : array of shape (n,) or None

        Returns
        -------
        value
            Prediction of the node: class shares (K,) or the mean of y as float.
        targets : array of shape (K, n)
            Weighted targets w_i t_i.
        """
        raise NotImplementedError

    # ======================================================
    # Best split
    # ======================================================
    def _find_best_split_feature(self, column, targets, weights):
        """
        Return (score, threshold) of the best split of one feature, or None without any split.

        column has shape (n,), targets (K, n), and weights (n,) or None.
        """
        xp = backend.xp
        n_samples = len(column)
        order = xp.argsort(column)
        column = column[order]

        # Cut i leaves i + 1 samples on the left. The limit counts samples, not weights.
        n_left = xp.arange(1, n_samples)
        n_right = n_samples - n_left
        valid = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        valid &= column[1:] != column[:-1]  # equal values cannot be separated

        S_left, S_right = _left_and_right_sums(targets[:, order])  # (K, n - 1)
        if weights is None:
            W_left, W_right = n_left.astype(backend.DTYPE), n_right.astype(backend.DTYPE)
        else:
            W_left, W_right = _left_and_right_sums(weights[order])
        score = (S_left**2 / W_left + S_right**2 / W_right).sum(axis=0)

        best = int(xp.where(valid, score, -xp.inf).argmax())
        if not valid[best]:
            return None
        return float(score[best]), _threshold_between(float(column[best]), float(column[best + 1]))

    def _find_best_split(self, X, targets, weights, max_features):
        """
        Return (feature, threshold) of the best split of a node, or None without any split.

        With max_features = m < d only m random features compete. If none of them has a split,
        e.g. they are constant in this node, the next features are tried in the same random
        order until one has a split.
        """
        n_features = X.shape[1]
        if max_features < n_features:
            # A host generator, because the order controls a Python loop.
            features = np.random.permutation(n_features).tolist()
        else:
            features = range(n_features)

        best = None
        for count, feature in enumerate(features):
            if count >= max_features and best is not None:
                break
            split = self._find_best_split_feature(X[:, feature], targets, weights)
            if split is not None and (best is None or split[0] > best[0]):
                best = (*split, feature)
        return None if best is None else (best[2], best[1])

    # ======================================================
    # Building
    # ======================================================
    def _build_tree(self, X, y, sample_weight):
        """
        Build the tree from checked data and set root.

        The nodes wait on a stack instead of in recursive calls, so the depth of the tree has
        no limit. A split without gain is allowed: no single split of XOR lowers the impurity,
        but the next ones separate the classes. So a node becomes a leaf only if

        - it reached max_depth or has fewer than min_samples_split samples,
        - it is pure, which means that all values in y are equal, or
        - no feature has a split that leaves min_samples_leaf samples on both sides.

        Purity is not tested with the variance, because the rounded mean of equal numbers can
        differ from them, and because the variance depends on the unit of y.
        """
        xp = backend.xp
        max_features = _resolve_max_features(X.shape[1], self.max_features)
        weights = _check_sample_weight(sample_weight, len(X))
        if weights is not None:
            # A sample with weight 0 must not move a threshold or count in min_samples_leaf.
            used = weights > 0
            X, y, weights = X[used], y[used], weights[used]

        root = _TreeNode()
        nodes = []
        stack = [(root, X, y, weights, 0)]
        while stack:
            node, X_node, y_node, w_node, depth = stack.pop()
            nodes.append(node)
            n_samples = len(y_node)
            node.value, targets = self._summarize(y_node, w_node)

            if self.max_depth is not None and depth >= self.max_depth:
                continue
            if n_samples < max(2, self.min_samples_split) or (y_node == y_node[0]).all():
                continue
            split = self._find_best_split(X_node, targets, w_node, max_features)
            if split is None:
                continue

            feature, threshold = split
            left = X_node[:, feature] <= threshold
            if not 0 < int(left.sum()) < n_samples:
                # The threshold always separates two samples. If it did not, one child would
                # equal this node and the loop would never end.
                continue
            node.is_leaf, node.feature, node.threshold = False, feature, threshold
            node.left, node.right = _TreeNode(), _TreeNode()
            # The left child is on the top of the stack, so it is built first (preorder).
            for child, rows in ((node.right, ~left), (node.left, left)):
                w_child = None if w_node is None else w_node[rows]
                stack.append((child, X_node[rows], y_node[rows], w_child, depth + 1))

        self.root = root
        self.n_features_ = X.shape[1]
        self._threshold = xp.asarray([node.threshold or 0.0 for node in nodes], backend.DTYPE)

    # ======================================================
    # Prediction
    # ======================================================
    def _find_leaves(self, X):
        """Check X of shape (n, d) and return the leaf of every sample as a list of nodes."""
        _check_fitted(self, self._threshold)
        leaves = []
        for x in _check_X(X, self.n_features_):
            node = self.root
            while not node.is_leaf:
                node = node.left if x[node.feature] <= node.threshold else node.right
            leaves.append(node)
        return leaves
