"""Shared data, scikit-learn references and tree readers for the tests of lunarlearn.ml.tree."""

import numpy as np
from sklearn import tree as sk

from tests.helpers import _as_numpy

CLASSIFIER, REGRESSOR = "DecisionTreeClassifier", "DecisionTreeRegressor"
NAMES = (CLASSIFIER, REGRESSOR)


def build(name, **kwargs):
    from lunarlearn.ml import tree

    return getattr(tree, name)(**kwargs)


def tensor(values, **kwargs):
    """Return a tensor that keeps the dtype of integer labels."""
    from lunarlearn.core import Tensor

    values = np.asarray(values)
    if values.dtype.kind in "iu":
        kwargs.setdefault("dtype", values.dtype)
    return Tensor(values, **kwargs)


def fit(name, X, y, *args, **kwargs):
    return build(name, **kwargs).fit(tensor(X), tensor(y), *args)


# ======================================================
# Data
# ======================================================
def single_precision(X):
    """Round to float32 and store as float64. scikit-learn always reads X in float32."""
    return np.asarray(X, dtype=np.float32).astype(np.float64)


def data(name, n=200):
    """Return X (n, 3) with distinct values and noisy targets, or labels -1, 3 and 4."""
    rng = np.random.default_rng(8 if name == REGRESSOR else 4)
    X = single_precision(rng.normal(size=(n, 3)))
    signal = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=n)
    if name == REGRESSOR:
        # Multiples of 1/256 stay exact in float32, also after adding 1e4.
        return X, np.round(signal * 256) / 256
    return X, np.array([-1, 3, 4])[np.digitize(signal, [-0.6, 0.5])]


def importance_data(name, n=300):
    """Return X (n, 5) without ties, and targets that depend less and less on the features.

    In small nodes different features often give the same split, so use min_samples_leaf=20.
    """
    rng = np.random.default_rng(12)
    X = single_precision(rng.normal(size=(n, 5)))
    signal = X @ [2.0, -1.0, 0.5, 0.2, 0.0] + X[:, 0] * X[:, 1] + 0.3 * rng.normal(size=n)
    if name == CLASSIFIER:
        return X, np.array([-1, 3, 4])[np.digitize(signal, [-0.6, 0.9])]
    return X, signal


def new_points(d=3, n=500):
    return single_precision(np.random.default_rng(1).normal(size=(n, d)))


def parity(n_bits, copies=1):
    """Return all vectors of bits and the parity of their sum. No single bit tells anything."""
    X = np.array(list(np.ndindex(*[2] * n_bits)), dtype=np.float64)
    X = np.tile(X, (copies, 1))
    return X, (X.sum(axis=1) % 2).astype(np.int64)


def ranked_features():
    """Return data in which every feature gives a worse best split than the one before it."""
    # Feature k has the classes in order, except that k samples of class 1 come first.
    n = 40
    y = np.repeat([0, 1], n // 2)
    X = np.stack([np.arange(float(n))] * 8, axis=1)
    for k in range(8):
        X[n - k :, k] -= 2 * n
    return X, y


# ======================================================
# References
# ======================================================
def reference(name, X, y, sample_weight=None, **kwargs):
    """Fit scikit-learn and require data on which the best split is always unique.

    scikit-learn visits the features in a random order, so another seed resolves a tie between
    features in another way. In one column it takes the lowest threshold, which becomes the
    highest one for -X. Without ties, the predictions therefore never change.
    """
    model = getattr(sk, name)
    points = new_points(X.shape[1])
    result = model(random_state=0, **kwargs).fit(X, y, sample_weight)
    expected = result.predict(points)
    for seed in (1, 2):
        for sign in (1, -1):
            other = model(random_state=seed, **kwargs).fit(sign * X, y, sample_weight)
            np.testing.assert_allclose(
                other.predict(sign * points), expected, rtol=1e-9, atol=1e-12,
                err_msg="The data have ties, so the reference tree is not unique",
            )
    return result


# ======================================================
# Reading a tree
# ======================================================
def nodes(model):
    """Return the nodes in preorder (node, left subtree, right subtree), like scikit-learn."""
    result, stack = [], [model.root]
    while stack:
        node = stack.pop()
        result.append(node)
        if not node.is_leaf:
            stack += [node.right, node.left]
    return result


def structure(model):
    """Return (feature, threshold) of every node in preorder, and None for a leaf."""
    return [None if node.is_leaf else (node.feature, node.threshold) for node in nodes(model)]


def features(model):
    """Return the features of the inner nodes in preorder."""
    return [node.feature for node in nodes(model) if not node.is_leaf]


def assert_same_tree(model, expected, *, rtol=1e-12, atol=1e-12):
    """Compare features, thresholds and node values with a scikit-learn tree."""
    actual, expected = nodes(model), expected.tree_
    is_leaf = expected.children_left == -1
    assert [node.is_leaf for node in actual] == is_leaf.tolist()
    inner = [node for node in actual if not node.is_leaf]
    assert [node.feature for node in inner] == expected.feature[~is_leaf].tolist()
    np.testing.assert_allclose(
        [node.threshold for node in inner], expected.threshold[~is_leaf], rtol=rtol, atol=atol
    )
    values = np.array([_as_numpy(node.value) for node in actual]).reshape(len(actual), -1)
    np.testing.assert_allclose(values, expected.value[:, 0], rtol=rtol, atol=atol)


def leaf_numbers(model, X):
    """Return the leaf of every sample, found here and not by the tested predict."""
    leaves = {id(node): number for number, node in enumerate(nodes(model))}
    result = []
    for x in X:
        node = model.root
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        result.append(leaves[id(node)])
    return np.array(result)


def leaf_impurity(name, leaves, y):
    """Return the mean Gini impurity or variance of the leaves, weighted by their samples."""
    # The Gini impurity equals the sum of variances of the one-hot columns.
    columns = y[:, None] == np.unique(y) if name == CLASSIFIER else y[:, None]
    columns = columns.astype(np.float64)
    total = sum(
        ((columns[leaves == leaf] - columns[leaves == leaf].mean(axis=0)) ** 2).sum()
        for leaf in np.unique(leaves)
    )
    return total / len(y)
