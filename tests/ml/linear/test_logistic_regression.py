"""LogisticRegression against scikit-learn: objective, stopping, graph and mixed precision.

The objective is mean cross-entropy + c / (2 n C) ||W||^2 without a penalty of the intercept.
c is 1, but 2 for two classes: softmax with the columns -w/2 and w/2 equals the binary model of
scikit-learn with w, and ||W||^2 = ||w||^2 / 2.
"""

import numpy as np
import pytest
from sklearn import linear_model as sk

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_OBJECTIVE = pytest.mark.xfail(strict=True, reason="K-663")
# scikit-learn 1.10 prefers alpha = 1 / C, which older versions do not have.
pytestmark = pytest.mark.filterwarnings("ignore:'C' was deprecated:FutureWarning")


def _data(n_classes):
    """Return overlapping classes of unequal sizes with standardized features."""
    rng = np.random.default_rng(0)
    y = np.arange(60) % 5 % 4 % n_classes  # shares 3:2 or 2:2:1
    X = rng.normal(size=(n_classes, 3))[y] + rng.normal(size=(60, 3))
    return (X - X.mean(axis=0)) / X.std(axis=0), y


def _tensors(n_classes):
    """Return the data as tensors. Labels in arrays and lists fail today because of K-663."""
    from lunarlearn.core import Tensor

    X, y = _data(n_classes)
    return Tensor(X), Tensor(y, dtype=np.int64)


def _momentum(**kwargs):
    """Full-batch gradient descent with momentum: 300 steps give probabilities exact to 1e-6."""
    from lunarlearn.ml.linear import LogisticRegression
    from lunarlearn.nn.optim.optimizers import SGDMomentum

    return LogisticRegression(**{"lr": 3.0, "optim": SGDMomentum, "max_iter": 300, **kwargs})


def _reference(X, y, **kwargs):
    return sk.LogisticRegression(tol=1e-12, max_iter=10_000, **kwargs).fit(X, y)


def _objective(X, y, W, b, C):
    """Return the objective for W (d, K) and b (K,)."""
    logits = X @ W + b
    logits = logits - logits.max(axis=1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    factor = 2 if W.shape[1] == 2 else 1
    return -log_p[np.arange(len(y)), y].mean() + factor / (2 * len(y) * C) * (W**2).sum()


# ======================================================
# Objective
# ======================================================
@_OBJECTIVE
@pytest.mark.parametrize(
    ("C", "fit_intercept"), [(0.05, True), (1.0, True), (20.0, True), (1.0, False)]
)
@pytest.mark.parametrize("n_classes", [2, 3])
def test_matches_sklearn(lunar, n_classes, C, fit_intercept):
    X, y = _data(n_classes)
    reference = _reference(X, y, C=C, fit_intercept=fit_intercept)
    # tol=0 runs all steps.
    model = _momentum(C=C, fit_intercept=fit_intercept, tol=0.0).fit(X, y)
    for values in (X, 2 * X[::7] - 0.5):
        actual = _as_numpy(model.predict_proba(values))
        np.testing.assert_allclose(actual, reference.predict_proba(values), rtol=0, atol=1e-6)
        np.testing.assert_array_equal(_as_numpy(model.predict(values)), reference.predict(values))
    assert model.score(X, y) == pytest.approx(reference.score(X, y))


@_OBJECTIVE
@pytest.mark.parametrize("n_classes", [2, 3])
def test_weights_match_sklearn(lunar, n_classes):
    X, y = _data(n_classes)
    reference = _reference(X, y)
    model = _momentum(tol=0.0).fit(X, y)
    coef, intercept = _as_numpy(model.coef_), _as_numpy(model.intercept_)
    assert coef.shape == (n_classes, 3)
    assert intercept.shape == (n_classes,)
    if n_classes == 2:
        # scikit-learn has one row, the difference of the scores of both classes.
        coef, intercept = coef[1:] - coef[:1], intercept[1:] - intercept[:1]
    np.testing.assert_allclose(coef, reference.coef_, rtol=0, atol=1e-5)
    np.testing.assert_allclose(intercept, reference.intercept_, rtol=0, atol=1e-5)


@pytest.mark.xfail(strict=True, reason="K-712")
def test_one_class_is_rejected(lunar):
    # Without a second class there is nothing to separate (D-156).
    from lunarlearn.ml.linear import LogisticRegression

    X, _ = _tensors(2)
    for label in (0, 3):
        y = lunar.Tensor(np.full(60, label), dtype=np.int64)
        assert_rejects(LogisticRegression(max_iter=1).fit, X, y)


# ======================================================
# Stopping
# ======================================================
@_OBJECTIVE
def test_tol_stops_the_training(lunar):
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _data(3)
    best = _momentum(tol=0.0).fit(X, y)
    optimum = _objective(X, y, best.W.data, best.b.data, 1.0)
    steps, gaps = [], []
    for tol in (1e-2, 1e-4, 1e-6):
        model = LogisticRegression(lr=0.5, max_iter=1000, tol=tol).fit(X, y)
        assert type(model.n_iter_) is int
        steps.append(model.n_iter_)
        gaps.append(_objective(X, y, model.W.data, model.b.data, 1.0) - optimum)
    # A smaller tol needs more steps and ends closer to the minimum, always before max_iter.
    assert 1 <= steps[0] < steps[1] < steps[2] < 1000
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 1e-3


@_OBJECTIVE
def test_max_iter_limits_the_steps(lunar):
    model = _momentum(max_iter=7, tol=0.0).fit(*_data(2))
    assert model.n_iter_ == 7


@pytest.mark.parametrize("optimizer", ["SGD", "SGDMomentum", "Adam", "Ranger"])
def test_second_fit_starts_from_the_beginning(lunar, optimizer):
    # Buffers and step counters of the optimizer belong to one fit (D-156).
    from lunarlearn.ml.linear import LogisticRegression
    from lunarlearn.nn.optim import optimizers

    X, y = _tensors(3)
    options = {"optim": getattr(optimizers, optimizer), "max_iter": 8}
    expected = LogisticRegression(**options).fit(X, y)
    model = LogisticRegression(**options).fit(-2 * X, y)
    model.fit(X, y)
    np.testing.assert_allclose(model.W.data, expected.W.data, rtol=1e-12)
    np.testing.assert_allclose(model.b.data, expected.b.data, rtol=1e-12)


# ======================================================
# Autograd
# ======================================================
@pytest.mark.xfail(strict=True, reason="K-426")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("source", ["vector", "matrix"])
def test_features_with_a_graph(lunar, source, device):
    # The graph of the features is freed by the first backward. Features are constants of fit.
    from lunarlearn.ml.linear import LogisticRegression

    if device == "gpu":
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    if source == "vector":
        leaf = X = lunar.Tensor([-2.0, -1.0, 1.0, 2.0], requires_grad=True)
    else:
        values = [[-2.0, 0.5], [-1.0, 0.0], [1.0, 1.0], [2.0, -0.5]]
        leaf = lunar.Tensor(values, requires_grad=True)
        X = leaf * 2 + 1
    y = lunar.Tensor([0, 0, 1, 1], dtype=np.int64)
    model = LogisticRegression(max_iter=3).fit(X, y)
    expected = LogisticRegression(max_iter=3).fit(lunar.Tensor(X.data.copy()), y)

    assert leaf.grad is None and X.grad is None
    assert X.requires_grad
    np.testing.assert_allclose(_as_numpy(model.W), _as_numpy(expected.W), rtol=1e-6)
    assert np.abs(_as_numpy(model.W)).max() > 0
    result = model.predict_proba(X)
    assert not result.requires_grad and not result._prev


@pytest.mark.xfail(strict=True, reason="K-712")
def test_fit_inside_no_grad(lunar):
    # Training needs a graph of its own, whatever mode the user has set.
    from lunarlearn.core.backend import backend
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _tensors(3)
    expected = LogisticRegression(max_iter=5).fit(X, y)
    assert np.abs(expected.W.data).max() > 0.01
    with backend.no_grad():
        model = LogisticRegression(max_iter=5).fit(X, y)
        assert not backend.is_grad_enabled()
    np.testing.assert_array_equal(model.W.data, expected.W.data)
    np.testing.assert_array_equal(model.b.data, expected.b.data)


# ======================================================
# Mixed precision
# ======================================================
@pytest.fixture
def amp(lunar, gpu, monkeypatch):
    from lunarlearn.amp import amp

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(256)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    amp.STATE.scaler.step = 3
    return amp


def _assert_iteration_finished(amp):
    assert not amp.STATE.loss_scaled
    assert not amp.STATE.unscaled and not amp.STATE.stepped


@pytest.mark.gpu
@pytest.mark.parametrize("n_classes", [2, 3])
def test_mixed_precision(lunar, amp, n_classes):
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _tensors(n_classes)
    # Few small steps: the loss still falls by about 1e-3 per step, so tol cannot end the loop.
    model = LogisticRegression(lr=0.1, max_iter=10).fit(X, y)
    # All gradients are finite, so the scale doubles after every 3 steps.
    assert amp.STATE.scaler.good_steps == 10
    assert amp.STATE.scaler.scale == 256 * 2**3
    _assert_iteration_finished(amp)

    plain = LogisticRegression(lr=0.1, max_iter=10).fit(X, y, use_amp=False)
    assert amp.STATE.scaler.good_steps == 10
    assert model.W.data.dtype == np.float32
    actual, expected = (
        _as_numpy(fitted.predict_proba(X, use_amp=False)) for fitted in (model, plain)
    )
    # float16 has a unit roundoff of 2**-11 = 4.9e-4. The logits are a product in half precision.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-3)
    assert np.abs(expected - 1 / n_classes).max() > 0.1  # the model has learned something
    half = _as_numpy(model.predict_proba(X))
    np.testing.assert_allclose(half, actual, rtol=0, atol=2e-3)


@pytest.mark.gpu
@_OBJECTIVE
def test_early_stop_finishes_the_scaled_iteration(lunar, amp):
    # Otherwise the next training would start with a scaled loss.
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _data(2)
    model = LogisticRegression(lr=0.5, max_iter=300, tol=1e-3).fit(X, y)
    assert 3 < model.n_iter_ < 300
    # Every step counts, also the last one.
    assert amp.STATE.scaler.good_steps == model.n_iter_
    _assert_iteration_finished(amp)
