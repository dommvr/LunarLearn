import math
from abc import abstractmethod

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, _check_fitted, _check_X
from lunarlearn.ml.tree.utils import (
    _left_and_right_sums,
    _normalize_importances,
    _threshold_between,
    _TreeNode,
)

# Largest number of elements in the array of targets (K, b, n) sorted in one step.
_BLOCK_SIZE = 2**22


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

    Ties go to the first feature and then to the lowest threshold. A tie means equal scores after
    rounding, so trees in float32 and float64 can choose different splits in a tie.

    The score also gives the importance of the features. In W I - W_left I_left - W_right I_right,
    the decrease of the impurity I in a split, the terms with ||t_i||^2 cancel, and

        decrease = score - ||S||^2 / W

    is left. The importance of feature j is the sum of the decreases of all splits by j, divided
    by W of the root and then by the sum over all features. The last division cancels W of the
    root, so the code leaves it out.

    Subclasses implement _summarize and _impurity_decrease. The parameters are described there too.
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
        self.feature_importances_ = None  # xp.ndarray shape (d,)
        # Sums of the decreases in the unit 4^_importance_exponent, before the divisions.
        self._raw_importances: np.ndarray | None = None
        self._importance_exponent = 0

        # The same tree as arrays with one entry per node, see _flatten.
        self._nodes: list[_TreeNode] | None = None
        self._feature = None
        self._threshold = None
        self._left = None
        self._right = None
        self._depth: int | None = None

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
        statistic : array of shape ()
            The number that _impurity_decrease needs. It is not read here, because reading a
            value waits for the GPU, see _find_best_split_block.
        """
        raise NotImplementedError

    @abstractmethod
    def _impurity_decrease(self, score: float, statistic: float) -> tuple[float, int]:
        """
        Return score - ||S||^2 / W of a split node and the exponent e of its unit 4^e.

        Rounding can make the difference slightly negative. The caller replaces it by 0.
        """
        raise NotImplementedError

    # ======================================================
    # Best split
    # ======================================================
    def _find_best_split_block(self, X, targets, weights, statistic):
        """
        Return the best split of several features at once, or None without any split.

        Parameters
        ----------
        X : array of shape (b, n)
            One row per feature.
        targets : array of shape (K, n)
        weights : array of shape (n,) or None
        statistic : array of shape ()
            From _summarize. It is only read here, together with the other values.

        Returns
        -------
        score : float
        row : int
            Row of the best feature in X.
        threshold : float
        left, right : arrays of shape (n_left,) and (n_right,)
            Positions of the samples on both sides of the threshold.
        statistic : float
        """
        xp = backend.xp
        n_samples = X.shape[1]
        order = xp.argsort(X, axis=1)
        X_sorted = xp.take_along_axis(X, order, axis=1)

        # Cut i leaves i + 1 samples on the left.
        n_left = xp.arange(1, n_samples, dtype=backend.DTYPE)
        S_left, S_right = _left_and_right_sums(targets[:, order])  # (K, b, n - 1)
        if weights is None:
            W_left, W_right = n_left, n_samples - n_left  # (n - 1,)
        else:
            W_left, W_right = _left_and_right_sums(weights[order])  # (b, n - 1)
        score = (S_left**2 / W_left + S_right**2 / W_right).sum(axis=0)  # (b, n - 1)

        # Equal values cannot be separated, and the limit counts samples, not weights.
        min_leaf = max(1, self.min_samples_leaf)
        score[X_sorted[:, 1:] == X_sorted[:, :-1]] = -xp.inf
        score[:, : min_leaf - 1] = -xp.inf
        score[:, n_samples - min_leaf :] = -xp.inf

        # In a tie argmax takes the first element. The rows are features and the columns are
        # sorted, so this is the first feature and then the lowest threshold.
        best = score.argmax()
        # score has one column less than X_sorted, so the flat index grows by 1 in every row.
        lower = best + best // (n_samples - 1)
        # Reading a value waits for the GPU, so all of them are joined and read once.
        found = (
            best, score.ravel()[best], X_sorted.ravel()[lower], X_sorted.ravel()[lower + 1], statistic
        )
        best, score, lower, upper, statistic = xp.stack([v.astype(xp.float64) for v in found]).tolist()
        if score == -math.inf:
            return None
        row, cut = divmod(int(best), n_samples - 1)
        left, right = order[row, : cut + 1], order[row, cut + 1 :]
        return score, row, _threshold_between(lower, upper), left, right, statistic

    def _find_best_split(self, X, targets, weights, statistic, max_features):
        """
        Return the best split of a node, or None without any split.

        X has shape (d, n). With max_features = m < d only m random features compete. If none
        of them has a split, e.g. they are constant in this node, the next features are tried in
        the same random order until one has a split.

        Returns
        -------
        feature : int
        threshold : float
        left, right : arrays of shape (n_left,) and (n_right,)
            Positions of the samples of both children.
        statistic, score : float
            The arguments of _impurity_decrease.
        """
        n_features = len(X)
        if max_features < n_features:
            # A host generator, because the order controls a Python loop.
            features = np.random.permutation(n_features)
        else:
            features = np.arange(n_features)

        # Many features at once need a large array (K, b, n), so they are split into blocks.
        size = max(1, _BLOCK_SIZE // targets.size)
        blocks = [features[i : min(i + size, max_features)] for i in range(0, max_features, size)]
        best = None
        for block in blocks:
            split = self._find_best_split_block(
                X if len(block) == n_features else X[block], targets, weights, statistic
            )
            if split is not None and (best is None or split[0] > best[0]):
                best = (split[0], block[split[1]], *split[2:])
        for feature in features[max_features:]:
            if best is not None:
                break
            split = self._find_best_split_block(
                X[feature : feature + 1], targets, weights, statistic
            )
            if split is not None:
                best = (split[0], feature, *split[2:])
        return None if best is None else (int(best[1]), *best[2:], best[0])

    # ======================================================
    # Building
    # ======================================================
    def _build_tree(self, X, y, weights, max_features):
        """
        Build the tree and set root.

        The arguments are ready to use: X and y from _check_X_y, weights from
        _check_sample_weight and max_features from _resolve_max_features. fit calls these
        functions before it changes the first attribute, so a fit that fails keeps the old model.

        The nodes wait on a stack instead of in recursive calls, so the depth of the tree has
        no limit. A split without gain is allowed: no single split of XOR lowers the impurity,
        but the next ones separate the classes. So a node becomes a leaf only if

        - it reached max_depth or has fewer than min_samples_split samples,
        - it is pure, which means that all values in y are equal, or
        - no feature has a split that leaves min_samples_leaf samples on both sides.

        Purity is not tested with the variance, because the rounded mean of equal numbers can
        differ from them, and because the variance depends on the unit of y.
        """
        if weights is not None:
            # A sample with weight 0 must not move a threshold or count in min_samples_leaf.
            used = weights > 0
            X, y, weights = X[used], y[used], weights[used]

        # One row per feature: every column of the data is then contiguous in memory, which makes
        # sorting and cumulative sums faster.
        X = X.T.copy()  # (d, n)
        n_features = len(X)

        root = _TreeNode()
        nodes, deepest = [], 0
        importances, root_exponent = np.zeros(n_features), None
        stack = [(root, X, y, weights, 0)]
        while stack:
            node, X_node, y_node, w_node, depth = stack.pop()
            nodes.append(node)
            deepest = max(deepest, depth)
            n_samples = len(y_node)
            node.value, targets, statistic = self._summarize(y_node, w_node)

            if self.max_depth is not None and depth >= self.max_depth:
                continue
            if n_samples < max(2, self.min_samples_split) or (y_node == y_node[0]).all():
                continue
            split = self._find_best_split(X_node, targets, w_node, statistic, max_features)
            if split is None:
                continue

            feature, threshold, left, right, statistic, score = split
            if len(left) == 0 or len(right) == 0:
                # A cut always separates two samples. If it did not, one child would equal this
                # node and the loop would never end.
                continue
            node.is_leaf, node.feature, node.threshold = False, feature, threshold
            decrease, exponent = self._impurity_decrease(score, statistic)
            if root_exponent is None:
                root_exponent = exponent  # the first node is the root
            # Every node divides its targets by another 2^exponent, and the decrease has their
            # squares. In the unit of the root no square can overflow, whatever the unit of y.
            importances[feature] += math.ldexp(max(0.0, decrease), 2 * (exponent - root_exponent))
            node.left, node.right = _TreeNode(), _TreeNode()
            # The left child is on the top of the stack, so it is built first (preorder).
            for child, rows in ((node.right, right), (node.left, left)):
                w_child = None if w_node is None else w_node[rows]
                stack.append((child, X_node[:, rows], y_node[rows], w_child, depth + 1))

        self.root = root
        self.n_features_ = n_features
        self._raw_importances = importances
        self._importance_exponent = root_exponent or 0
        self.feature_importances_ = backend.xp.asarray(
            _normalize_importances(self._raw_importances), dtype=backend.DTYPE
        )
        self._flatten(nodes, deepest)

    def _flatten(self, nodes, depth):
        """
        Store the tree as arrays, so that all samples can move down at once.

        A node is its position in nodes. A leaf is its own left and right child, so a sample
        that has reached a leaf stays there. Its feature and threshold do not matter.
        """
        xp = backend.xp
        number = {id(node): i for i, node in enumerate(nodes)}

        def children(side):
            return xp.asarray(
                [i if node.is_leaf else number[id(getattr(node, side))]
                 for i, node in enumerate(nodes)]
            )

        self._nodes, self._depth = nodes, depth
        self._feature = xp.asarray([0 if node.is_leaf else node.feature for node in nodes])
        self._threshold = xp.asarray(
            [0.0 if node.is_leaf else node.threshold for node in nodes], dtype=backend.DTYPE
        )
        self._left, self._right = children("left"), children("right")

    # ======================================================
    # Prediction
    # ======================================================
    def _leaf_numbers(self, X):
        """
        Check X of shape (n, d) and return the leaf of every sample.

        All samples move down one level per step, so the number of array operations is the
        depth of the tree and not the number of samples or nodes. This matters on the GPU,
        where every operation has a fixed cost and an `if` on an array waits for the GPU.

        Returns
        -------
        array of shape (n,)
            Positions in the list _nodes.
        """
        _check_fitted(self, self._threshold)
        X = _check_X(X, self.n_features_)
        xp = backend.xp
        rows = xp.arange(len(X))
        index = xp.zeros(len(X), dtype=self._left.dtype)  # everything starts in the root
        for _ in range(self._depth):
            goes_left = X[rows, self._feature[index]] <= self._threshold[index]
            index = xp.where(goes_left, self._left[index], self._right[index])
        return index
