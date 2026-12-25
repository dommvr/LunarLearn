"""Rules shared by all ensembles: seeds, repeated fit, one estimator, one class, wrong arguments."""

import numpy as np
import pytest

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.ensemble.ensemble_checks import (
    CLASSIFIERS,
    NAMES,
    RANDOM,
    REGRESSORS,
    build,
    data,
    data_for,
    fit,
    main_output,
    output,
)
from tests.ml.tree.tree_checks import new_points, nodes, tensor

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_seed_decides_the_model(lunar, request, name, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    X, y = data_for(name, n=60)
    points = new_points(n=50)
    model = build(name, n_estimators=3, max_depth=2)

    def predictions(seed):
        # Always the same object, so nothing may be left from the previous fit.
        lunar.set_seed(seed)
        assert model.fit(tensor(X), tensor(y)) is model
        assert len(model.estimators_) == 3
        return main_output(model, points)

    first = predictions(0)
    others = [predictions(seed) for seed in (1, 2)]
    np.testing.assert_array_equal(predictions(0), first)
    if name in RANDOM:
        assert any(not np.array_equal(other, first) for other in others)


@pytest.mark.parametrize("name", [name for name in REGRESSORS if name in RANDOM])
def test_one_random_tree(lunar, name):
    # The average and the median of one tree are the tree. It gets all columns of X.
    X, y = data()
    model = fit(name, X, y, n_estimators=1, max_depth=3)
    (tree,) = model.estimators_
    points = new_points()
    np.testing.assert_allclose(output(model, points), output(tree, points), rtol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_many_samples_equal_small_parts(lunar, name):
    # The trees are evaluated together in blocks of a limited size. 20 000 samples are more than
    # one block holds even for a single tree.
    X, y = data_for(name, n=60)
    model = fit(name, X, y, n_estimators=3, max_depth=3)
    points = new_points(n=20_000)
    parts = [main_output(model, part) for part in np.split(points, 40)]
    np.testing.assert_array_equal(main_output(model, points), np.concatenate(parts))


@pytest.mark.parametrize("name", NAMES)
def test_sample_on_a_threshold_goes_left(lunar, name):
    # Every split is x <= 1, the midpoint of 0 and 2, so x = 1 belongs to the samples with x = 0.
    X, y = np.repeat([0.0, 2.0], 10)[:, None], np.repeat([0, 1], 10)
    model = fit(name, X, y, n_estimators=3)
    assert {node.threshold for tree in model.estimators_ for node in nodes(tree)} <= {1.0, None}
    left, middle, right = main_output(model, np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(middle, left)
    assert not np.array_equal(middle, right)


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_failed_fit_keeps_the_ensemble(lunar, name):
    # New classes with the old trees would give wrong labels. The errors of a forest and of
    # AdaBoost come from the first tree, so fit already knows the new classes then.
    X, y = data_for(name, n=60)
    model = fit(name, X, y, n_estimators=3, max_depth=2)
    points = new_points(n=50)
    expected = output(model, points), output(model, points, "predict_proba")
    labels = y + 7
    if name == "RandomForestClassifier":
        model.max_features = "half"
    elif name == "AdaBoostClassifier":
        X, labels = np.ones((4, 3)), np.array([7, 8, 7, 8])  # no tree is better than a guess
    else:
        labels = np.arange(60) % 3 + 7
    with pytest.raises(ValueError):
        model.fit(tensor(X), tensor(labels))
    np.testing.assert_array_equal(_as_numpy(model.classes_), [0, 1])
    np.testing.assert_array_equal(output(model, points), expected[0])
    np.testing.assert_array_equal(output(model, points, "predict_proba"), expected[1])


def test_forest_accepts_one_class(lunar):
    X, _ = data(n=20)
    model = fit("RandomForestClassifier", X, np.full(20, 7), n_estimators=3)
    np.testing.assert_array_equal(_as_numpy(model.classes_), [7])
    np.testing.assert_array_equal(output(model, X, "predict_proba"), np.ones((20, 1)))
    np.testing.assert_array_equal(output(model, X), np.full(20, 7))


@pytest.mark.parametrize("name", [name for name in CLASSIFIERS if name not in RANDOM])
def test_boosting_rejects_one_class(lunar, name):
    X, _ = data(n=20)
    assert_rejects(build(name).fit, tensor(X), tensor(np.full(20, 7)))
    with pytest.raises(ValueError, match="(?i)class"):
        fit(name, X, np.full(20, 7))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n_estimators", [0, -1])
def test_wrong_number_of_estimators(lunar, name, n_estimators):
    X, y = data_for(name, n=20)
    with pytest.raises(ValueError, match="n_estimators"):
        fit(name, X, y, n_estimators=n_estimators)
