import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _check_fitted, _check_X
from lunarlearn.ml.tree.utils import _normalize_importances

# Largest number of pairs (tree, sample) that move down the trees at the same time. On the CPU a
# small block stays in the cache. On the GPU every operation has a fixed cost, so a large block is
# better, and the limit only keeps the memory small.
_CPU_BLOCK_SIZE = 2**14
_GPU_BLOCK_SIZE = 2**20


def _check_model_and_X(model, X):
    """
    Check an ensemble and the data of a prediction. Return X as a matrix of the backend dtype.

    Parameters
    ----------
    model : estimator with a list of decision trees in estimators_, None before fit
    X : Tensor, array or list of shape (n, d) or (n,)

    Returns
    -------
    array of shape (n, d)
        It may share memory with the data of the user, so never write to it.

    Raises
    ------
    ValueError
        If X has another number of features than in fit, no samples, or NaN or infinity.
    RuntimeError
        If the model is not fitted, or if X or the model is on another device than the active
        backend.
    """
    _check_fitted(model, model.estimators_)
    # A list is on no device, but the arrays of the trees show where the model is.
    tree = model.estimators_[0]
    _check_fitted(model, tree._threshold)
    return _check_X(X, tree.n_features_)


def _bootstrap_counts(n_samples):
    """
    Draw n_samples samples with replacement and return how often each one was drawn.

    A tree fitted with these counts as sample_weight has the same impurities and leaf values as
    a tree fitted to copies of the drawn samples, but no rows are copied. A sample that was not
    drawn has the weight 0, and the tree leaves it out.
    """
    xp = backend.xp
    rows = xp.random.randint(0, n_samples, size=n_samples)
    return xp.bincount(rows, minlength=n_samples)


def _tree_predictions(trees, X):
    """
    Yield the predictions of the trees one after another, computed for many trees at once.

    The result is the same as tree.predict(X) for a regressor and tree.predict_proba(X) for a
    classifier. The arrays of m trees are joined, so together they are one table of nodes, in
    which the children of tree t are shifted by the number of nodes before it. All m * n pairs
    (tree, sample) then move down one level per step, and the number of array operations is the
    largest depth and not the sum of all depths. X is also checked only once.

    Parameters
    ----------
    trees : list of fitted decision trees of the same kind
    X : array of shape (n, d)
        Checked data from _check_model_and_X.

    Yields
    ------
    array of shape (n,) or (n, K)
        One array for every tree. K is the number of classes.
    """
    xp = backend.xp
    n_samples = len(X)
    block_size = _GPU_BLOCK_SIZE if backend.get_device() == "gpu" else _CPU_BLOCK_SIZE
    n_trees = max(1, block_size // n_samples)
    rows = xp.arange(n_samples)
    for start in range(0, len(trees), n_trees):
        block = trees[start : start + n_trees]
        roots, n_nodes = [], 0  # number of the root of every tree in the joined table
        for tree in block:
            roots.append(n_nodes)
            n_nodes += len(tree._nodes)
        feature = xp.concatenate([tree._feature for tree in block])
        threshold = xp.concatenate([tree._threshold for tree in block])
        left = xp.concatenate([tree._left + root for tree, root in zip(block, roots, strict=True)])
        right = xp.concatenate(
            [tree._right + root for tree, root in zip(block, roots, strict=True)]
        )

        index = xp.repeat(xp.asarray(roots)[:, None], n_samples, axis=1)  # (m, n)
        for _ in range(max(tree._depth for tree in block)):
            goes_left = X[rows, feature[index]] <= threshold[index]
            index = xp.where(goes_left, left[index], right[index])

        # Boosting changes the values of the leaves after fit, so read them from the nodes.
        values = [node.value for tree in block for node in tree._nodes]
        if isinstance(values[0], float):
            values = xp.asarray(values, dtype=backend.DTYPE)
        else:
            values = xp.concatenate(values).reshape(n_nodes, -1).astype(backend.DTYPE)
        yield from values[index]  # (m, n) or (m, n, K)


# ======================================================
# Feature importances
# ======================================================
def _forest_importances(trees):
    """
    Return the importances of a random forest, an array (d,) of the backend dtype.

    This is the mean of the normalized importances of the trees that have a split, divided by
    its sum. The sum of the trees is enough: the number of trees cancels in the division, and a
    tree without a split adds only zeros.
    """
    # NumPy on both devices: the trees keep these numbers on the host.
    rows = [_normalize_importances(tree._raw_importances) for tree in trees]
    return backend.xp.asarray(_normalize_importances(sum(rows)), dtype=backend.DTYPE)


def _gradient_boosting_importances(trees):
    """
    Return the importances of gradient boosting, an array (d,) of the backend dtype.

    Here the importances are averaged before they are normalized. Later trees are fitted to
    smaller residuals, so they decrease the variance less and count less. All trees have the same
    W of the root, the number of samples, so it cancels too.
    """
    # Every tree has its own unit 4^exponent. The largest one is common, so nothing overflows.
    largest = max(tree._importance_exponent for tree in trees)
    rows = [
        np.ldexp(tree._raw_importances, 2 * (tree._importance_exponent - largest))
        for tree in trees
    ]
    return backend.xp.asarray(_normalize_importances(sum(rows)), dtype=backend.DTYPE)


def _weighted_importances(trees, weights):
    """
    Return the importances of AdaBoost, an array (d,) of the backend dtype.

    This is the mean of the normalized importances, weighted by the votes of the trees:
    sum_m alpha_m importances_m / sum_m alpha_m.
    """
    rows = [
        weight * _normalize_importances(tree._raw_importances)
        for tree, weight in zip(trees, weights, strict=True)
    ]
    return backend.xp.asarray(sum(rows) / sum(weights), dtype=backend.DTYPE)
