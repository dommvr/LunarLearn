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
from tests.ml.tree.tree_checks import new_points, tensor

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


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason="K-666"))
        if name.startswith("RandomForest") else name
        for name in REGRESSORS if name in RANDOM
    ],
)
def test_one_random_tree(lunar, name):
    # The average and the median of one tree are the tree. It gets all columns of X.
    X, y = data()
    model = fit(name, X, y, n_estimators=1, max_depth=3)
    (tree,) = model.estimators_
    points = new_points()
    np.testing.assert_allclose(output(model, points), output(tree, points), rtol=1e-12)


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
