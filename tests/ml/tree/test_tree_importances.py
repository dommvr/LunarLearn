"""feature_importances_ of both decision trees: the mean decrease in impurity, as in scikit-learn.

    importance_j = sum over nodes split by j of (W I - W_left I_left - W_right I_right) / W_root

divided by its sum over the features. In small nodes different features often give the same
split, and scikit-learn then chooses one at random, so the data here need min_samples_leaf=20.
"""

import numpy as np
import pytest

from tests.helpers import _as_numpy
from tests.ml.tree.tree_checks import (
    CLASSIFIER,
    NAMES,
    REGRESSOR,
    build,
    fit,
    importance_data,
    parity,
    reference,
    tensor,
)

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_KWARGS = {"min_samples_leaf": 20}


def _use(lunar, request, device):
    """Select float64 on the CPU or float32 on the GPU and return the tolerance."""
    if device == "cpu":
        return 1e-12
    request.getfixturevalue("gpu")
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    return 2e-6


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_matches_sklearn(lunar, request, name, weighted, device):
    atol = _use(lunar, request, device)
    X, y = importance_data(name)
    weights = np.random.default_rng(3).uniform(0.1, 3, len(X)) if weighted else None
    expected = reference(name, X, y, weights, **_KWARGS).feature_importances_
    model = build(name, **_KWARGS)
    assert model.feature_importances_ is None
    model.fit(tensor(X), tensor(y), sample_weight=weights)
    actual = model.feature_importances_
    assert isinstance(actual, lunar.backend.backend.xp.ndarray)
    assert actual.shape == (5,)
    assert actual.dtype == lunar.backend.backend.DTYPE
    np.testing.assert_allclose(_as_numpy(actual), expected, rtol=0, atol=atol)
    assert float(actual.sum()) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_large_offset_and_float32(lunar, name):
    lunar.set_dtype("float32")
    X, y = importance_data(name)
    expected = reference(name, X, y, **_KWARGS).feature_importances_
    if name == REGRESSOR:
        y = y + 1000
    model = fit(name, X, y, **_KWARGS)
    np.testing.assert_allclose(model.feature_importances_, expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("offset", [1e5, 1e6])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.xfail(strict=True, reason="K-763")
def test_offset_of_float32_targets(lunar, request, weighted, offset, device):
    # A constant added to y changes no variance, so it must not change the importances.
    _use(lunar, request, device)
    lunar.set_dtype("float32")
    X, y = importance_data(REGRESSOR)
    # float32 numbers near 1e6 are multiples of 1/16, so y and y + offset are both exact.
    y = np.round(16 * y) / 16
    np.testing.assert_array_equal((y + offset).astype(np.float32), y + offset)
    weights = np.random.default_rng(3).uniform(0.1, 3, len(X)) if weighted else None
    expected = reference(REGRESSOR, X, y, weights, **_KWARGS).feature_importances_

    def importances(targets):
        model = build(REGRESSOR, **_KWARGS)
        model.fit(tensor(X), tensor(targets), sample_weight=weights)
        return _as_numpy(model.feature_importances_)

    centered = importances(y)
    np.testing.assert_allclose(centered, expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(importances(y + offset), centered, rtol=0, atol=2e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale", [1e-20, 1e15])
def test_unit_of_float32_targets(lunar, request, scale, device):
    _use(lunar, request, device)
    lunar.set_dtype("float32")
    X, y = importance_data(REGRESSOR)
    expected = reference(REGRESSOR, X, y, **_KWARGS).feature_importances_
    model = fit(REGRESSOR, X, scale * y, **_KWARGS)
    np.testing.assert_allclose(_as_numpy(model.feature_importances_), expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_squares_outside_the_range_of_float64(lunar, scale):
    X, y = importance_data(REGRESSOR)
    expected = reference(REGRESSOR, X, y, **_KWARGS).feature_importances_
    model = fit(REGRESSOR, X, scale * y, **_KWARGS)
    np.testing.assert_allclose(model.feature_importances_, expected, rtol=0, atol=1e-12)


def test_nodes_of_different_scale(lunar):
    # Feature 0 separates targets near -1000 and 1000. Feature 1 explains the rest, which is
    # 1000 times smaller, so its two gains are 10^6 times smaller.
    X = np.array([[a, b] for a in (0.0, 1.0) for b in (0.0, 1.0)])
    y = np.array([-1001.0, -999.0, 999.0, 1001.0])
    model = fit(REGRESSOR, X, y)
    # The variance falls from 10^6 + 1 to 1 in the root and from 1 to 0 in both children.
    np.testing.assert_allclose(
        model.feature_importances_, np.array([1e6, 1]) / (1e6 + 1), rtol=1e-12
    )


@pytest.mark.parametrize("name", NAMES)
def test_only_the_root_and_constant_features(lunar, name):
    X, y = importance_data(name)
    np.testing.assert_array_equal(fit(name, X, y, max_depth=0).feature_importances_, np.zeros(5))
    np.testing.assert_array_equal(
        fit(name, X, np.ones(len(X), dtype=int)).feature_importances_, np.zeros(5)
    )
    X[:, 1] = 7
    importances = fit(name, X, y, **_KWARGS).feature_importances_
    assert importances[1] == 0 and importances[0] > 0
    # One feature gets everything.
    np.testing.assert_allclose(fit(name, X[:, :1], y).feature_importances_, [1.0], rtol=1e-15)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_splits_without_gain(lunar, request, name, device):
    # The first split of a parity has no gain, and rounding must not make it negative.
    _use(lunar, request, device)
    X, y = parity(2, copies=3)
    root_only = _as_numpy(fit(name, X, y, max_depth=1).feature_importances_)
    np.testing.assert_array_equal(root_only, np.zeros(2))
    np.testing.assert_allclose(_as_numpy(fit(name, X, y).feature_importances_), [0, 1], atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_blocks_of_features(lunar, monkeypatch, name):
    from lunarlearn.ml.tree import base_decision_tree

    X, y = importance_data(name)
    expected = fit(name, X, y, **_KWARGS).feature_importances_
    monkeypatch.setattr(base_decision_tree, "_BLOCK_SIZE", 1)
    np.testing.assert_allclose(
        fit(name, X, y, **_KWARGS).feature_importances_, expected, rtol=1e-12
    )


@pytest.mark.parametrize("name", NAMES)
def test_second_fit_starts_again(lunar, name):
    X, y = importance_data(name)
    model = fit(name, X, y, **_KWARGS)
    first = model.feature_importances_.copy()
    model.fit(tensor(X[:, ::-1].copy()), tensor(y))
    model.fit(tensor(X), tensor(y))
    np.testing.assert_array_equal(model.feature_importances_, first)
    with pytest.raises(ValueError):
        model.fit(tensor(X), tensor(y[:-1]))
    np.testing.assert_array_equal(model.feature_importances_, first)


def test_rounding_gives_no_negative_importance(lunar):
    # y = (a + b) mod 7 has the same class shares, 1/7, on both sides of every split by one
    # feature, so the root has no gain. In float32 the computed one is -1.9e-6, because 1/7 is
    # not exact.
    lunar.set_dtype("float32")
    X = np.tile(np.array(list(np.ndindex(7, 7)), dtype=np.float64), (3, 1))
    y = X.sum(axis=1).astype(np.int64) % 7
    importances = fit(CLASSIFIER, X, y, max_depth=2).feature_importances_
    np.testing.assert_array_equal(importances, [0, 1])
