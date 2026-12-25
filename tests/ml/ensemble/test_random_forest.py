"""Random forests: bootstrap samples, features drawn for every split, averaging and quality.

A forest is random, so it is compared with scikit-learn by its quality on test data. Everything
that does not depend on the draws is compared exactly.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn import ensemble as sk
from sklearn.model_selection import train_test_split

from tests.helpers import _as_numpy
from tests.ml.ensemble.ensemble_checks import FORESTS, build, data, data_for, fit, main_output, output
from tests.ml.tree.tree_checks import (
    features,
    new_points,
    parity,
    ranked_features,
    single_precision,
    structure,
    tensor,
)
from tests.ml.tree.tree_checks import reference as tree_reference

_TREES = {
    "RandomForestClassifier": "DecisionTreeClassifier",
    "RandomForestRegressor": "DecisionTreeRegressor",
}
_K_666 = pytest.mark.xfail(strict=True, reason="K-666")


# ======================================================
# Bootstrap samples
# ======================================================
def _rare_class(labels):
    """Return three separate groups of 20, 1 and 20 samples on a line."""
    X = np.concatenate([np.linspace(0, 1, 20), [10], np.linspace(20, 21, 20)])[:, None]
    return X, np.repeat(labels, [20, 1, 20])


@_K_666
@pytest.mark.parametrize("labels", [(2, 5, 9), (5, 2, 9), (2, 9, 5), (-4, 0, 7)])
def test_class_missing_in_a_bootstrap_sample(lunar, labels):
    # A sample is missing in (1 - 1/n)^n = 36% of the bootstrap samples, and here the rare class
    # is missing with it. The probabilities of such a tree have only two columns.
    X, y = _rare_class(labels)
    classes = np.sort(labels)
    for seed in range(20):
        lunar.set_seed(seed)
        model = fit("RandomForestClassifier", X, y, n_estimators=5)
        np.testing.assert_array_equal(_as_numpy(model.classes_), classes)
        assert model.n_classes_ == 3
        probabilities = output(model, X, "predict_proba")
        assert probabilities.shape == (41, 3)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        # Every tree separates both large groups, so their probabilities are exactly 0 and 1.
        large = np.arange(41) != 20
        np.testing.assert_allclose(probabilities[large], (y[:, None] == classes)[large], atol=1e-12)
        np.testing.assert_array_equal(output(model, X)[large], y[large])


@pytest.mark.parametrize(
    "name", [pytest.param(FORESTS[0], marks=_K_666), FORESTS[1]]
)
def test_share_of_trees_with_one_sample(lunar, name):
    # A tree predicts 1 for the middle sample only if its bootstrap sample has it. The average of
    # the trees is therefore the share 1 - (1 - 1/n)^n of draws of n from n with replacement.
    X, y = _rare_class((0, 1, 0))
    if name == FORESTS[0]:
        y = _rare_class((0, 1, 2))[1]
    trees = 300
    prediction = main_output(fit(name, X, y, n_estimators=trees), X[20:21]).reshape(-1)
    share = 1 - (1 - 1 / 41) ** 41
    error = np.sqrt(share * (1 - share) / trees)
    # Allow 5 standard errors.
    assert prediction[1 if name == FORESTS[0] else 0] == pytest.approx(share, abs=5 * error)


@pytest.mark.parametrize("name", FORESTS)
def test_without_randomness_equals_one_tree(lunar, name):
    # The same data and all features give the same tree every time.
    X, y = data((0.3, 0.3, 0.4)) if name == FORESTS[0] else data()
    kwargs = {"min_samples_leaf": 10}
    expected = tree_reference(_TREES[name], X, y, **kwargs)
    points = new_points()
    for n_estimators in (1, 4):
        model = fit(
            name, X, y, n_estimators=n_estimators, bootstrap=False, max_features=None, **kwargs
        )
        assert len(model.estimators_) == n_estimators
        np.testing.assert_allclose(output(model, points), expected.predict(points), rtol=1e-12)
        if name == FORESTS[0]:
            np.testing.assert_allclose(
                output(model, points, "predict_proba"), expected.predict_proba(points), atol=1e-12
            )


@pytest.mark.parametrize("name", FORESTS)
@pytest.mark.parametrize(
    "limit", [{"max_depth": 2}, {"min_samples_split": 40}, {"min_samples_leaf": 20}], ids=str
)
def test_limits_reach_the_trees(lunar, name, limit):
    X, y = data_for(name)
    expected = tree_reference(_TREES[name], X, y, **limit)
    model = fit(name, X, y, n_estimators=2, bootstrap=False, max_features=None, **limit)
    points = new_points()
    np.testing.assert_allclose(output(model, points), expected.predict(points), rtol=1e-12)


# ======================================================
# Features
# ======================================================
@pytest.mark.parametrize(
    ("name", "expected"),
    [(FORESTS[0], "sqrt"), pytest.param(FORESTS[1], 1.0, marks=_K_666)],
)
def test_default_max_features(lunar, name, expected):
    assert build(name).max_features == expected


@_K_666
@pytest.mark.parametrize("name", FORESTS)
def test_every_split_draws_its_features(lunar, name):
    # The parity of 3 bits needs all three features in one tree. With one feature per tree no
    # tree could learn it, while one random feature per split still gives full trees.
    X, y = parity(3)
    for seed in range(5):
        lunar.set_seed(seed)
        model = fit(name, X, y, n_estimators=3, max_features=1, bootstrap=False)
        np.testing.assert_allclose(output(model, X), y, atol=1e-12)
        for tree in model.estimators_:
            assert set(features(tree)) == {0, 1, 2}


@_K_666
@pytest.mark.parametrize("name", FORESTS)
@pytest.mark.parametrize(("max_features", "count"), [(1, 1), (0.5, 4), ("sqrt", 2)])
def test_number_of_candidates(lunar, name, max_features, count):
    # The best of `count` different candidates is never one of the last count - 1 features, and
    # all the others can be the best one. Feature 0 wins whenever it is drawn, with probability
    # count / 8. The same test of the trees explains the number of trees.
    X, y = ranked_features()
    trees = 500
    model = fit(
        name, X, y, n_estimators=trees, max_depth=1, max_features=max_features, bootstrap=False
    )
    used = [tree.root.feature for tree in model.estimators_]
    assert set(used) == set(range(8 - count + 1))
    share = count / 8
    error = 5 * np.sqrt(share * (1 - share) / trees)
    assert used.count(0) / trees == pytest.approx(share, abs=error)


@pytest.mark.parametrize("name", FORESTS)
@pytest.mark.parametrize("max_features", [0.0, 1.5, "half"])
def test_wrong_max_features(lunar, name, max_features):
    X, y = data_for(name, n=20)
    with pytest.raises(ValueError, match="max_features"):
        fit(name, X, y, n_estimators=2, max_features=max_features)


# ======================================================
# Averaging and quality
# ======================================================
def test_probabilities_are_averaged_and_not_voted(lunar):
    # Two of three trees prefer class 0 only slightly, and the third one is sure of class 1. The
    # mean probability of class 1 is (0.4 + 0.4 + 1) / 3 = 0.6, although it loses the vote 1:2.
    X = np.zeros((10, 1))
    model = fit("RandomForestClassifier", X, np.repeat([0, 1], 5), n_estimators=3, bootstrap=False)
    for tree, share in zip(model.estimators_, (0.4, 0.4, 1.0), strict=True):
        tree.root.value = np.array([1 - share, share])
    np.testing.assert_allclose(output(model, X[:1], "predict_proba"), [[0.4, 0.6]])
    np.testing.assert_array_equal(output(model, X[:1]), [1])


@pytest.mark.parametrize("name", FORESTS)
def test_trees_of_a_forest_differ(lunar, name):
    X, y = data_for(name)
    model = fit(name, X, y, n_estimators=5, max_features=None)
    trees = [structure(tree) for tree in model.estimators_]
    assert all(trees[i] != trees[j] for i in range(5) for j in range(i))


@pytest.mark.parametrize("name", FORESTS)
def test_quality_on_real_data(lunar, name):
    classifies = name == FORESTS[0]
    X, y = (datasets.load_wine if classifies else datasets.load_diabetes)(return_X_y=True)
    X = single_precision(X)
    # Small forests of small trees keep the test fast. All other arguments have their defaults.
    kwargs = {"n_estimators": 15, "min_samples_leaf": 1 if classifies else 5}
    ours, expected = [], []
    for seed in range(3):
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
        lunar.set_seed(seed)
        ours.append(fit(name, X_train, y_train, **kwargs).score(tensor(X_test), tensor(y_test)))
        for state in range(3):
            model = getattr(sk, name)(random_state=state, **kwargs).fit(X_train, y_train)
            expected.append(model.score(X_test, y_test))
    assert np.mean(ours) >= np.mean(expected) - _QUALITY_TOLERANCE[name]


# Other seeds change the mean score of this library with a standard deviation of 0.012 (accuracy)
# and 0.018 (R^2). The tolerance is 3 to 4 of them. The default max_features has its own test,
# because its effect on R^2 is smaller than this.
_QUALITY_TOLERANCE = {FORESTS[0]: 0.04, FORESTS[1]: 0.07}
