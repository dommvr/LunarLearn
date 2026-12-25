"""AdaBoost: SAMME for classes (Zhu et al. 2009) and AdaBoost.R2 for regression (Drucker 1997).

SAMME fits every tree with the sample weights w and draws nothing, so without ties the whole
model equals scikit-learn. With the weighted error e and K classes a tree gets the weight

    alpha = learning_rate * (log((1 - e) / e) + log(K - 1)),

and the weights of wrong samples are multiplied by exp(alpha).

AdaBoost.R2 draws the training samples of every tree with probabilities w. The loss of sample i
is L_i = |y_i - h(x_i)| / max |y - h(x)|, the mean loss is e = sum(w L), and with
beta = e / (1 - e) the tree gets the weight learning_rate * log(1 / beta), while w is multiplied
by beta^((1 - L) * learning_rate). The prediction is the weighted median of the trees.
"""

from functools import lru_cache

import numpy as np
import pytest
from sklearn import datasets
from sklearn import ensemble as sk
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from tests.helpers import _as_numpy
from tests.ml.ensemble.ensemble_checks import data, fit, output, plan_trees, reference
from tests.ml.tree.tree_checks import new_points, single_precision, tensor
from tests.ml.tree.tree_checks import fit as fit_tree

CLASSIFIER, REGRESSOR = "AdaBoostClassifier", "AdaBoostRegressor"

_SHARES = {2: (0.35, 0.65), 3: (0.2, 0.5, 0.3), 5: (0.14, 0.23, 0.26, 0.16, 0.21)}

_K728 = pytest.mark.xfail(strict=True, reason="K-728")


def _reference(X, y, max_depth=1, **kwargs):
    stump = DecisionTreeClassifier(max_depth=max_depth)
    return reference(CLASSIFIER, X, y, estimator=stump, **kwargs)


@lru_cache(maxsize=None)
def _boosted_stumps(n_classes, learning_rate):
    """Return training data and the scikit-learn model after 20 rounds."""
    X, y = data(_SHARES[n_classes])
    return X, y, _reference(X, y, n_estimators=20, learning_rate=learning_rate)


def _assert_same_boosting(model, expected, rounds=None, *, rtol=1e-9):
    """Compare tree weights and errors. scikit-learn fills unused rounds with 0 and 1."""
    rounds = len(expected.estimators_) if rounds is None else rounds
    assert len(model.estimators_) == rounds
    for name in ("estimator_weights_", "estimator_errors_"):
        actual = _as_numpy(getattr(model, name))
        np.testing.assert_allclose(actual, getattr(expected, name)[:rounds], rtol=rtol, atol=1e-10)


# ======================================================
# Classifier: scikit-learn
# ======================================================
@pytest.mark.parametrize("learning_rate", [1.0, 0.5])
@pytest.mark.parametrize("n_estimators", [1, 20])
@pytest.mark.parametrize("n_classes", _SHARES)
def test_classifier_matches_sklearn(lunar, n_classes, n_estimators, learning_rate):
    X, y, expected = _boosted_stumps(n_classes, learning_rate)
    assert len(expected.estimators_) == 20
    if n_classes == 5:
        # Trees that are better than chance, 1 - 1/K = 0.8, but would end binary boosting.
        assert expected.estimator_errors_.max() > 0.5
    # Labels with gaps show an encoded label used as a class or the other way round.
    labels = np.array([-7, 1, 2, 30, 31])[:n_classes]
    kwargs = {"n_estimators": n_estimators, "learning_rate": learning_rate}
    model = fit(CLASSIFIER, X, labels[y], **kwargs)
    _assert_same_boosting(model, expected, n_estimators)
    np.testing.assert_array_equal(_as_numpy(model.classes_), labels)
    for points in (X, new_points()):
        codes = list(expected.staged_predict(points))[n_estimators - 1]
        np.testing.assert_array_equal(output(model, points), labels[codes])


def test_deeper_trees_match_sklearn(lunar):
    X, y = data(_SHARES[3], n=300)
    expected = _reference(X, y, max_depth=2, n_estimators=10)
    model = fit(CLASSIFIER, X, y, max_depth=2, n_estimators=10)
    _assert_same_boosting(model, expected)
    points = new_points()
    np.testing.assert_array_equal(output(model, points), expected.predict(points))


def test_classifier_uses_no_random_numbers(lunar):
    X, y = data(_SHARES[3])
    results = []
    for seed in (0, 1):
        lunar.set_seed(seed)
        expected = np.random.rand(3)
        lunar.set_seed(seed)
        results.append(_as_numpy(fit(CLASSIFIER, X, y, n_estimators=10).estimator_weights_))
        np.testing.assert_array_equal(np.random.rand(3), expected)
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_probabilities_follow_the_votes(lunar, dtype):
    lunar.set_dtype(dtype)
    X, y = data(_SHARES[3])
    model = fit(CLASSIFIER, X, y, n_estimators=10)
    points = new_points()
    probabilities = output(model, points, "predict_proba")
    assert probabilities.shape == (len(points), 3)
    assert probabilities.dtype == dtype
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_array_equal(probabilities.argmax(axis=1), output(model, points))
    # A class with a larger sum of tree weights has a larger probability. Labels are the codes.
    votes = sum(
        float(weight) * (np.rint(output(tree, points))[:, None] == np.arange(3))
        for weight, tree in zip(model.estimator_weights_, model.estimators_, strict=True)
    )
    for low, high in ((0, 1), (1, 2), (0, 2)):
        clear = np.abs(votes[:, low] - votes[:, high]) > 1e-3
        np.testing.assert_array_equal(
            (votes[:, low] < votes[:, high])[clear],
            (probabilities[:, low] < probabilities[:, high])[clear],
        )


# ======================================================
# Classifier: planned trees
# ======================================================
def _plan_classifier(monkeypatch, y, plan):
    from lunarlearn.ml.ensemble import adaboost_classifier

    n, classes = len(y), np.unique(y)
    # Samples far away show every class to the trees, also one that the plan never predicts.
    extra = (1000.0 + np.arange(len(classes)), classes)
    X = np.arange(float(n))
    plan_trees(monkeypatch, adaboost_classifier, "DecisionTreeClassifier", X, plan, extra)
    return X[:, None]


def test_classifier_formulas_by_hand(lunar, monkeypatch):
    # K = 3. Tree 1 is wrong on samples 0, 1 and 2 of 6. For two classes e1 = 1/2 would be a
    # guess, but here alpha1 = log(1) + log(2) = log(2). The weights of the wrong samples
    # double: w = (2, 2, 2, 1, 1, 1) / 9. Tree 2 is wrong on samples 0 and 3: e2 = 3/9 and
    # alpha2 = log(2) + log(2) = log(4). w = (8, 2, 2, 4, 1, 1) / 18. Tree 3 is wrong on 1, 2
    # and 5: e3 = 5/18, alpha3 = log(13/5) + log(2) = log(26/5).
    y = np.array([0, 1, 2, 0, 1, 2])
    plan = [[1, 2, 0, 0, 1, 2], [2, 1, 2, 1, 1, 2], [0, 0, 1, 0, 1, 1]]
    X = _plan_classifier(monkeypatch, y, plan)
    model = fit(CLASSIFIER, X, y, n_estimators=3)
    np.testing.assert_allclose(_as_numpy(model.estimator_errors_), [1 / 2, 3 / 9, 5 / 18])
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), np.log([2, 4, 26 / 5]))
    # Votes, e.g. sample 2: class 0 has log(2), class 1 log(5.2) and class 2 log(4), so 1 wins.
    # Sample 0: class 1 log(2), class 2 log(4), class 0 log(5.2). Sample 1: 2, 1, 0.
    # Sample 3: class 0 has log(2) + log(5.2) against log(4). Sample 5: log(8) against log(5.2).
    np.testing.assert_array_equal(output(model, X), [0, 0, 1, 0, 1, 2])


def test_probabilities_are_the_softmax_of_the_votes(lunar, monkeypatch):
    # The trees of the test above have the weights log(2), log(4) and log(5.2). The softmax of the
    # votes is then a ratio of products (D-163). Sample 0 has the votes 0: log(5.2), 1: log(2) and
    # 2: log(4), so P = (5.2, 2, 4) / 11.2. Sample 3 has log(2) + log(5.2) for class 0 and log(4)
    # for class 1. A class without votes has exp(0) = 1. scikit-learn divides the votes by the sum
    # of all weights first, so its probabilities are closer to equal.
    y = np.array([0, 1, 2, 0, 1, 2])
    plan = [[1, 2, 0, 0, 1, 2], [2, 1, 2, 1, 1, 2], [0, 0, 1, 0, 1, 1]]
    X = _plan_classifier(monkeypatch, y, plan)
    probabilities = output(fit(CLASSIFIER, X, y, n_estimators=3), X, "predict_proba")
    products = np.array(
        [[5.2, 2, 4], [5.2, 4, 2], [2, 5.2, 4], [10.4, 4, 1], [1, 41.6, 1], [1, 5.2, 8]]
    )
    expected = products / products.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities, expected, rtol=1e-12)


def test_large_votes_stay_finite_in_float32(lunar, monkeypatch):
    # The first tree is wrong only on sample 0, so alpha = 100 log(3) = 110. exp(110) = 6e47 is
    # above the largest float32, both as the factor of a sample weight and in the softmax.
    lunar.set_dtype("float32")
    y = np.array([0, 1, 0, 1])
    X = _plan_classifier(monkeypatch, y, [[1, 1, 0, 1], [0, 0, 0, 1]])
    model = fit(CLASSIFIER, X, y, n_estimators=2, learning_rate=100.0)
    # Only sample 0 keeps a weight above 0, and the second tree is right there.
    np.testing.assert_allclose(_as_numpy(model.estimator_errors_), [1 / 4, 0], atol=1e-7)
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), [100 * np.log(3), 1], rtol=1e-6)
    # The first tree has nearly all votes.
    np.testing.assert_allclose(output(model, X, "predict_proba")[:, 1], [1, 1, 0, 1], atol=1e-6)


@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
def test_eps_limits_the_tree_weight(lunar, monkeypatch, name):
    # One of 10 samples is wrong, so both errors are 0.1 and the weight would be log(9). With
    # eps = 0.2 instead of 0.1 it is log(0.9 / 0.2) or log(0.8 / 0.2), depending on whether 1 - e
    # is limited too.
    y = np.repeat([0, 1], 5)
    plan = [np.append(y[:9], 0)]
    X = np.arange(10.0)
    for eps, low, high in ((1e-12, np.log(9), np.log(9)), (0.2, np.log(4), np.log(4.5))):
        with monkeypatch.context() as patch:
            if name == CLASSIFIER:
                _plan_classifier(patch, y, plan)
            else:
                _plan_regressor(patch, X, plan)
            model = fit(name, X, y, n_estimators=1, eps=eps)
        (weight,) = _as_numpy(model.estimator_weights_)
        assert low - 1e-9 <= weight <= high + 1e-9


@pytest.mark.parametrize("start", [0, 1])
def test_bad_tree_is_not_added(lunar, monkeypatch, start):
    # The second tree is wrong on sample 0 (w = 1/2 after the first round) and on sample 1
    # (w = 1/6), so e = 2/3 >= 1 - 1/2. Its weight log(1/2) would be negative.
    y = np.array([0, 1, 0, 1])
    plan = [[1, 1, 0, 1], [1, 0, 0, 1], [0, 1, 0, 1]]
    X = _plan_classifier(monkeypatch, y, plan[start:])
    if start == 1:
        # The first tree is wrong on 2 of 4 samples. This is exactly 1 - 1/K, so it is no better
        # than a guess. scikit-learn raises ValueError too, because nothing is left to predict.
        with pytest.raises(ValueError):
            fit(CLASSIFIER, X, y, n_estimators=3)
        return
    model = fit(CLASSIFIER, X, y, n_estimators=3)
    assert len(model.estimators_) == 1
    np.testing.assert_allclose(_as_numpy(model.estimator_errors_), [1 / 4])
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), [np.log(3)])
    np.testing.assert_array_equal(output(model, X), plan[0])


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", "float64"),
        pytest.param("cpu", "float32", marks=_K728),
        pytest.param("gpu", "float32", marks=[pytest.mark.gpu, _K728]),
    ],
)
def test_repeated_tree_is_a_guess(lunar, monkeypatch, device, dtype):
    # With learning_rate = 1 the new weights give the last tree exactly the error of a guess: its
    # wrong samples get the factor (1 - e) (K - 1) / e, so their share becomes 1 - 1/K. The same
    # tree again must therefore end the training, although rounding puts its error slightly below
    # 1/2 for n = 13, 20 and 23 in float64 and for other n in float32.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    for n in range(7, 25):
        y = np.arange(n) % 2
        plan = np.append(1 - y[:3], y[3:])  # wrong on three samples
        with monkeypatch.context() as patch:
            X = _plan_classifier(patch, y, [plan, plan])
            model = fit(CLASSIFIER, X, y, n_estimators=2)
        assert len(model.estimators_) == 1, n


def test_perfect_tree_is_the_last_one(lunar, monkeypatch):
    # log((1 - e) / e) is infinite for e = 0. scikit-learn gives this tree the weight 1.
    X, y = np.arange(6.0)[:, None], np.array([0, 0, 0, 1, 1, 1])
    expected = sk.AdaBoostClassifier(DecisionTreeClassifier(max_depth=1)).fit(X, y)
    model = fit(CLASSIFIER, X, y)
    assert len(model.estimators_) == 1
    _assert_same_boosting(model, expected)
    np.testing.assert_array_equal(output(model, X), y)

    # In the second round: 2 of 6 samples are wrong first, so alpha = log(2).
    plan = [[1, 1, 0, 1, 1, 1], y, 1 - y]
    X = _plan_classifier(monkeypatch, y, plan)
    model = fit(CLASSIFIER, X, y, n_estimators=3)
    np.testing.assert_allclose(_as_numpy(model.estimator_errors_), [1 / 3, 0], atol=1e-10)
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), [np.log(2), 1])
    np.testing.assert_array_equal(output(model, X), y)


def test_constant_features_cannot_be_boosted(lunar):
    # The tree is only a root and is wrong on half of the samples.
    with pytest.raises(ValueError):
        fit(CLASSIFIER, np.ones((4, 2)), np.array([0, 1, 0, 1]))


# ======================================================
# Regressor: weighted median
# ======================================================
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        # Columns: predictions of the trees for four samples, see below. The median is the
        # smallest prediction whose trees and all lower ones have at least half of the weight.
        ([1, 1, 1], [2, 5, 0, 7]),
        ([1, 1, 10], [100, 5, -1, 7]),  # one tree has more than half of the weight
        ([10, 1, 1], [1, 9, 0, 7]),
        ([2, 3, 4], [2, 5, 0, 7]),
        ([2, 1, 1], [1, 5, 0, 7]),  # exactly half, so the lower prediction
        ([1, 1, 2], [2, 5, -1, 7]),
    ],
)
def test_prediction_is_the_weighted_median(lunar, weights, expected, dtype):
    lunar.set_dtype(dtype)
    predictions = np.array([[1, 9, 0, 7], [2, 4, 3, 7], [100, 5, -1, 7]], dtype=np.float64)
    X = np.arange(4.0)[:, None]
    model = fit(REGRESSOR, X, np.arange(4.0), n_estimators=3)
    model.estimators_ = [fit_tree("DecisionTreeRegressor", X, row) for row in predictions]
    model.estimator_weights_ = tensor(np.array(weights, dtype=np.float64)).data
    np.testing.assert_array_equal(output(model, X), expected)
    # The median of one sample does not depend on the other samples.
    np.testing.assert_array_equal(output(model, X[2:3]), expected[2:3])


# ======================================================
# Regressor: planned trees
# ======================================================
def _plan_regressor(monkeypatch, X, plan):
    from lunarlearn.ml.ensemble import adaboost_regressor

    plan = np.asarray(plan, dtype=np.float64)
    return plan_trees(monkeypatch, adaboost_regressor, "DecisionTreeRegressor", X, plan)


def _boost_r2(y, plan, learning_rate):
    """Return the tree weights and the sample weights of every round, as in the docstring above."""
    w = np.full(len(y), 1 / len(y))
    tree_weights, sample_weights = [], []
    for predictions in plan:
        sample_weights.append(w)
        loss = np.abs(y - predictions)
        loss = loss / loss.max()
        error = (w * loss).sum()
        assert 0 < error < 0.5
        beta = error / (1 - error)
        tree_weights.append(learning_rate * np.log(1 / beta))
        w = w * beta ** ((1 - loss) * learning_rate)
        w = w / w.sum()
    return np.array(tree_weights), sample_weights


# For y = 0. The losses are predictions / largest prediction.
_PLAN = np.array([[1.0, 0, 0, 4], [3, 0, 1, 0], [0, 2, 0, 1]])


@pytest.mark.parametrize("learning_rate", [1.0, 0.4, 2.0])
def test_regressor_formulas(lunar, monkeypatch, learning_rate):
    X, y = np.arange(4.0), np.zeros(4)
    expected, _ = _boost_r2(y, _PLAN, learning_rate)
    _plan_regressor(monkeypatch, X, _PLAN)
    model = fit(REGRESSOR, X, y, n_estimators=3, learning_rate=learning_rate)
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), expected, rtol=1e-9)

    # The first round by hand: the mean loss is (1/4 + 1) / 4 = 5/16, so beta = 5/11.
    assert expected[0] == pytest.approx(learning_rate * np.log(11 / 5))


@pytest.mark.parametrize("learning_rate", [1.0, 0.4])
def test_samples_are_drawn_with_their_weights(lunar, monkeypatch, learning_rate):
    X, y = np.arange(4.0), np.zeros(4)
    _, sample_weights = _boost_r2(y, _PLAN, learning_rate)
    counts, repeats = np.zeros((3, 4)), 150
    for _ in range(repeats):
        with monkeypatch.context() as patch:
            received = _plan_regressor(patch, X, _PLAN)
            fit(REGRESSOR, X, y, n_estimators=3, learning_rate=learning_rate)
        for number, drawn in enumerate(received):
            assert drawn.shape == (4, 1)
            counts[number] += np.bincount(drawn[:, 0].astype(int), minlength=4)
    n = 4 * repeats
    for actual, w in zip(counts / n, sample_weights, strict=True):
        # Allow 4.5 standard errors in each of the 12 comparisons.
        assert (np.abs(actual - w) <= 4.5 * np.sqrt(w * (1 - w) / n)).all(), (actual, w)


def test_bad_regression_tree_is_not_added(lunar, monkeypatch):
    # The first tree has the losses (0, 0, 0, 1), so e = 1/4, beta = 1/3 and w = (1, 1, 1, 3) / 6.
    # The mean loss of the second tree is 2/3 >= 1/2. Drucker (1997) stops before such a tree. Its
    # weight log(1 / beta) = log(1/2) would be negative.
    X, y = np.arange(4.0), np.zeros(4)
    plan = [[0, 0, 0, 1.0], [1.0, 0, 0, 1], [0, 0, 0, 0]]
    _plan_regressor(monkeypatch, X, plan)
    model = fit(REGRESSOR, X, y, n_estimators=3)
    assert len(model.estimators_) == 1
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), [np.log(3)])
    np.testing.assert_allclose(output(model, X), plan[0], atol=1e-12)


@pytest.mark.parametrize("plan", [[5.0, 5, 0, 0], [5.0, 5, 5, 0]], ids=["half", "more"])
def test_only_regression_tree_is_kept(lunar, monkeypatch, plan):
    # The mean losses are 1/2 and 3/4. Without this tree there would be no model, so it stays, as
    # in scikit-learn, and the ensemble predicts what the tree predicts.
    X, y = np.arange(4.0), np.zeros(4)
    _plan_regressor(monkeypatch, X, [plan, [0.0, 0, 0, 1]])
    model = fit(REGRESSOR, X, y, n_estimators=2)
    assert len(model.estimators_) == 1
    np.testing.assert_allclose(output(model, X), plan, rtol=1e-12)


def test_samples_without_weight_do_not_scale_the_loss(lunar, monkeypatch):
    # The first tree is wrong on 3 of 12 samples: e = 1/4 and beta = 1/3. The other weights get the
    # factor 3^(-2000) = 0, so w = 1/3 for the first three. The second tree has its largest error
    # on sample 5, which has no weight any more. The largest error that counts is 4, so the losses
    # are 1, 0 and 1/4, e = 5/12 and beta = 5/7.
    X, y = np.arange(12.0), np.zeros(12)
    plan = np.zeros((2, 12))
    plan[0, :3] = 1
    plan[1, [0, 2, 5]] = 4, 1, 100
    received = _plan_regressor(monkeypatch, X, plan)
    model = fit(REGRESSOR, X, y, n_estimators=2, learning_rate=2000.0)
    assert set(received[1][:, 0]) <= {0, 1, 2}
    expected = 2000 * np.log([3, 7 / 5])
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), expected, rtol=1e-9)


@pytest.mark.parametrize("round_", [0, 1])
def test_perfect_regression_tree_is_the_last_one(lunar, monkeypatch, round_):
    # beta = 0 would give an infinite weight. scikit-learn uses 1.
    X, y = np.arange(4.0), np.array([3.0, 1, 4, 1])
    plan = [y + [0, 0, 0, 1], y, y + [1, 0, 0, 0]][1 - round_ :]
    _plan_regressor(monkeypatch, X, plan)
    model = fit(REGRESSOR, X, y, n_estimators=3 - (1 - round_))
    assert len(model.estimators_) == round_ + 1
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), [np.log(3), 1][1 - round_ :])


def test_regressor_quality_on_real_data(lunar):
    X, y = datasets.load_diabetes(return_X_y=True)
    X = single_precision(X)
    kwargs = {"n_estimators": 20}
    ours, expected = [], []
    for seed in range(3):
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
        lunar.set_seed(seed)
        ours.append(fit(REGRESSOR, X_train, y_train, **kwargs).score(tensor(X_test), tensor(y_test)))
        for state in range(3):
            model = sk.AdaBoostRegressor(random_state=state, **kwargs).fit(X_train, y_train)
            expected.append(model.score(X_test, y_test))
    assert np.mean(ours) >= np.mean(expected) - _QUALITY_TOLERANCE


# Other seeds change the mean R^2 of this library with a standard deviation of 0.018.
_QUALITY_TOLERANCE = 0.07


# ======================================================
# GPU
# ======================================================
@pytest.mark.gpu
def test_classifier_gpu_matches_sklearn(lunar, gpu):
    X, y = data(_SHARES[3], n=60)
    kwargs = {"n_estimators": 8}
    expected = _reference(X, y, **kwargs)
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = fit(CLASSIFIER, X, y, **kwargs)
    _assert_same_boosting(model, expected, rtol=1e-4)
    points = new_points(n=50)
    assert model.predict(tensor(points)).device == "gpu"
    np.testing.assert_array_equal(output(model, points), expected.predict(points))


@pytest.mark.gpu
def test_regressor_gpu(lunar, gpu, monkeypatch):
    # The draws differ from the CPU, but planned trees do not depend on them.
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    X, y = np.arange(4.0), np.zeros(4)
    expected, _ = _boost_r2(y, _PLAN, 0.4)
    _plan_regressor(monkeypatch, X, _PLAN)
    model = fit(REGRESSOR, X, y, n_estimators=3, learning_rate=0.4)
    np.testing.assert_allclose(_as_numpy(model.estimator_weights_), expected, rtol=1e-5)
    # Every tree has less than half of the weight, so the median is the middle prediction.
    assert expected.max() < expected.sum() / 2
    result = model.predict(tensor(X))
    assert result.device == "gpu"
    np.testing.assert_allclose(_as_numpy(result), np.median(_PLAN, axis=0), atol=1e-6)
