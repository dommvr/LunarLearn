"""Shared data, scikit-learn references and planned trees for the tests of lunarlearn.ml.ensemble."""

import numpy as np
from sklearn import ensemble as sk

from tests.helpers import _as_numpy
from tests.ml.tree.tree_checks import new_points, single_precision, tensor

FORESTS = ("RandomForestClassifier", "RandomForestRegressor")
CLASSIFIERS = ("RandomForestClassifier", "GradientBoostingClassifier", "AdaBoostClassifier")
REGRESSORS = ("RandomForestRegressor", "GradientBoostingRegressor", "AdaBoostRegressor")
NAMES = CLASSIFIERS + REGRESSORS
RANDOM = (*FORESTS, "AdaBoostRegressor")


def build(name, **kwargs):
    from lunarlearn.ml import ensemble

    return getattr(ensemble, name)(**kwargs)


def fit(name, X, y, **kwargs):
    return build(name, **kwargs).fit(tensor(X), tensor(y))


def output(model, X, method="predict"):
    """Return a copy of the result of a method as a NumPy array."""
    return np.array(_as_numpy(getattr(model, method)(tensor(X))))


def main_output(model, X):
    """Return probabilities of a classifier, which say more than labels, or predictions."""
    return output(model, X, "predict_proba" if hasattr(model, "predict_proba") else "predict")


# ======================================================
# Data
# ======================================================
def data(shares=None, seed=0, n=150):
    """Return X (n, 3) and noisy targets, or codes 0, 1, ... of classes with the given shares."""
    rng = np.random.default_rng(seed)
    X = single_precision(rng.normal(size=(n, 3)))
    signal = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=n)
    if shares is None:
        return X, np.round(signal * 256) / 256
    assert np.isclose(sum(shares), 1)
    return X, np.digitize(signal, np.quantile(signal, np.cumsum(shares)[:-1]))


def data_for(name, n=150):
    """Return data that fit the task of the class. Two classes suit every classifier."""
    return data((0.4, 0.6) if name in CLASSIFIERS else None, n=n)


# ======================================================
# References
# ======================================================
def reference(name, X, y, **kwargs):
    """Fit a scikit-learn boosting model and require data without ties.

    Another seed changes the order of the features, -X the order of the thresholds and -y the
    order of the classes. Without ties none of them changes the predictions.
    """
    model = getattr(sk, name)
    points = new_points(X.shape[1], n=200)

    def predictions(fitted, sign, label_sign):
        # Staged predictions show also a tie that later rounds would hide.
        if name in CLASSIFIERS:
            stages = np.array(list(fitted.staged_predict_proba(sign * points)))
            return stages[..., ::label_sign]  # -y has the classes in the opposite order
        return label_sign * np.array(list(fitted.staged_predict(sign * points)))

    result = model(random_state=0, **kwargs).fit(X, y)
    expected = predictions(result, 1, 1)
    for seed, sign, label_sign in ((1, -1, 1), (2, 1, -1), (3, -1, -1)):
        fitted = model(random_state=seed, **kwargs).fit(sign * X, label_sign * y)
        np.testing.assert_allclose(
            predictions(fitted, sign, label_sign), expected, rtol=1e-8, atol=1e-10,
            err_msg="The data have ties, so the reference model is not unique",
        )
    return result


# ======================================================
# Planned trees
# ======================================================
def plan_trees(monkeypatch, module, name, X, plan, extra=((), ())):
    """Replace the trees of an ensemble by trees with chosen predictions for X (n, 1).

    Tree t predicts plan[t][i] for X[i], whatever data it gets. These are real trees, fitted to
    the plan, so an ensemble may use any of their methods. `extra` holds more samples (X, y) for
    the fit, e.g. to show all classes to the trees. Returns the list of X passed to fit.
    """
    from lunarlearn.ml import tree

    base, received = getattr(tree, name), []

    class Planned(base):
        def fit(self, X_given, y_given, sample_weight=None):
            assert len(received) < len(plan), "The ensemble needs more trees than planned"
            targets = np.append(plan[len(received)], extra[1]).astype(np.asarray(plan).dtype)
            received.append(np.array(_as_numpy(X_given)))
            self.max_depth = None
            return super().fit(tensor(np.append(X, extra[0])[:, None]), tensor(targets))

    monkeypatch.setattr(module, name, Planned)
    return received
