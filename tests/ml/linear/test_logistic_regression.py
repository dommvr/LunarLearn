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
# scikit-learn 1.10 prefers alpha = 1 / C, which older versions do not have.
pytestmark = pytest.mark.filterwarnings("ignore:'C' was deprecated:FutureWarning")


def _data(n_classes):
    """Return overlapping classes of unequal sizes with standardized features."""
    rng = np.random.default_rng(0)
    y = np.arange(60) % 5 % 4 % n_classes  # shares 3:2 or 2:2:1
    X = rng.normal(size=(n_classes, 3))[y] + rng.normal(size=(60, 3))
    return (X - X.mean(axis=0)) / X.std(axis=0), y


def _tensors(n_classes):
    """Return the data as tensors, with int64 labels."""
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


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("C", [0.0, pytest.param(-1.0, marks=pytest.mark.slow)])
def test_non_positive_C_turns_the_penalty_off(lunar, C, n_classes):
    # The classes overlap, so the likelihood alone has a minimum with finite weights.
    X, y = _data(n_classes)
    reference = _reference(X, y, C=np.inf)
    model = _momentum(C=C, tol=0.0, max_iter=1000).fit(X, y)
    actual = _as_numpy(model.predict_proba(X))
    np.testing.assert_allclose(actual, reference.predict_proba(X), rtol=0, atol=1e-6)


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


@pytest.mark.parametrize("n_features", [3, 2])
def test_second_fit_releases_the_optimizer_state(lunar, n_features):
    # The buffers of the first fit would stay in memory forever, because nothing updates its
    # parameters again. The results would still be correct, so only the state shows it.
    from lunarlearn.ml.linear import LogisticRegression
    from lunarlearn.nn.optim.optimizers import Adam

    X, y = _data(3)
    model = LogisticRegression(optim=Adam, max_iter=3).fit(X, y)
    first = model.optimizer
    model.fit(X[:, :n_features], y)
    assert model.optimizer is not first
    assert isinstance(model.optimizer, Adam)
    assert len(model.optimizer.state) == 2
    assert set(model.optimizer.state) == {model.W, model.b}
    assert model.W.shape == (n_features, 3)


# ======================================================
# Autograd
# ======================================================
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
def test_early_stop_finishes_the_scaled_iteration(lunar, amp):
    # Otherwise the next training would start with a scaled loss.
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _data(2)
    model = LogisticRegression(lr=0.5, max_iter=300, tol=1e-3).fit(X, y)
    assert 3 < model.n_iter_ < 300
    # Every step counts, also the last one.
    assert amp.STATE.scaler.good_steps == model.n_iter_
    _assert_iteration_finished(amp)


@pytest.mark.gpu
def test_skipped_step_is_not_convergence(lunar, amp):
    # A step with infinite gradients changes no weights, so the next loss is exactly the same.
    from lunarlearn.ml.linear import LogisticRegression

    # The gradient of a logit is up to scale / n, and float16 ends at 65504, so 2**24 overflows.
    scaler = amp.STATE.scaler
    scaler.scale = 2.0**24
    scaler.step = 1000  # the scale never grows here, so it counts the skipped steps
    X, y = _data(3)
    model = LogisticRegression(lr=0.1, max_iter=30, tol=1e-6).fit(X, y)

    skipped = round(np.log2(2**24 / scaler.scale))
    assert skipped >= 2  # with one skipped step there would be no two equal losses in a row
    assert model.n_iter_ == 30  # the loss still falls by more than tol per step
    assert scaler.good_steps == 30 - skipped
    assert np.abs(_as_numpy(model.W)).max() > 0.1
    _assert_iteration_finished(amp)


def _slow_data():
    """Return 3 classes on which 300 small steps are far from the minimum."""
    rng = np.random.default_rng(3)
    y = np.arange(200) % 3
    X = rng.normal(size=(3, 5))[y] + rng.normal(size=(200, 5))
    return (X - X.mean(axis=0)) / X.std(axis=0), y


@pytest.mark.gpu
def test_mixed_precision_does_not_stop_too_early(lunar, amp):
    # Float16 values between 0.25 and 0.5 differ by 2.4e-4. A loss rounded to them does not change
    # in many steps, although it still falls.
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _slow_data()

    def fit(max_iter, use_amp):
        model = LogisticRegression(lr=0.1, max_iter=max_iter).fit(X, y, use_amp=use_amp)
        W, b = _as_numpy(model.W).astype(np.float64), _as_numpy(model.b).astype(np.float64)
        return model, _objective(X, y, W, b, 1.0)

    plain, expected = fit(300, use_amp=False)
    _, before = fit(299, use_amp=False)
    assert plain.n_iter_ == 300
    # Logits in float16 leave a noise of 1e-5 to 2e-5 in the loss. The last step is above it.
    assert before - expected > 4e-5

    model, objective = fit(300, use_amp=True)
    assert amp.STATE.scaler.good_steps > 0  # the training did use mixed precision
    assert model.n_iter_ == 300
    assert objective == pytest.approx(expected, abs=1e-5)
    _assert_iteration_finished(amp)


@pytest.mark.gpu
def test_largest_loss_scale_skips_no_step(lunar, amp):
    # The gradient of the loss is the scale itself. 65536 is the largest scale of the scaler, but
    # it is infinite in float16, which ends at 65504.
    from lunarlearn.ml.linear import LogisticRegression

    scaler = amp.STATE.scaler
    scaler.scale = 65536.0
    model = LogisticRegression(lr=0.1, max_iter=30).fit(*_slow_data())
    assert model.n_iter_ == 30
    assert scaler.good_steps == 30
    assert scaler.scale == 65536
    _assert_iteration_finished(amp)


# Mixed precision needs CUDA also for data on the CPU.
@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("tol", [0.0, 1e-6])
def test_training_without_any_step_is_an_error(lunar, amp, tol, device):
    # Features above 65504 are infinite in float16, so every gradient is infinite too. AMP skips
    # all steps, and W = 0 always predicts the first class.
    from lunarlearn.ml.linear import LogisticRegression

    lunar.use_gpu(warmup=False) if device == "gpu" else lunar.use_cpu()
    X, y = _data(3)
    model = LogisticRegression(max_iter=10, tol=tol).fit(X, y)
    before, probabilities = dict(vars(model)), _as_numpy(model.predict_proba(X))
    with pytest.raises(ValueError, match="LogisticRegression") as info:
        model.fit(1e5 * X, y)
    message = str(info.value)
    assert "use_amp" in message and "scale" in message.lower()
    _assert_iteration_finished(amp)
    assert vars(model).keys() == before.keys()
    for key, value in before.items():
        assert vars(model)[key] is value, key
    np.testing.assert_array_equal(_as_numpy(model.predict_proba(X)), probabilities)

    new = LogisticRegression(max_iter=10, tol=tol)
    with pytest.raises(ValueError, match="use_amp"):
        new.fit(1e5 * X, y)
    with pytest.raises(RuntimeError, match="not fitted"):
        new.predict(X)
    # The advice works.
    model = LogisticRegression(lr=1e-10, max_iter=10, tol=tol).fit(1e5 * X, y, use_amp=False)
    assert np.abs(_as_numpy(model.W)).max() > 0


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_some_or_no_steps_are_not_an_error(lunar, amp, device):
    from lunarlearn.ml.linear import LogisticRegression

    lunar.use_gpu(warmup=False) if device == "gpu" else lunar.use_cpu()
    X, y = _data(3)
    amp.STATE.scaler.scale = 2.0**24  # the first gradients are infinite in float16
    model = LogisticRegression(max_iter=30).fit(X, y)
    assert amp.STATE.scaler.scale <= 2.0**22
    assert np.abs(_as_numpy(model.W)).max() > 0.1

    model = LogisticRegression(max_iter=0).fit(1e5 * X, y)
    assert model.n_iter_ == 0
    np.testing.assert_array_equal(_as_numpy(model.W), 0)
    np.testing.assert_allclose(_as_numpy(model.predict_proba(X)), 1 / 3, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("outer_step", [False, True])
def test_interrupted_amp_fit(lunar, amp, outer_step):
    from lunarlearn.ml.linear import LogisticRegression
    from lunarlearn.nn.optim.optimizers import SGD

    class Broken(SGD):
        def step(self, params):
            raise RuntimeError("interrupted optimizer")

    X, y = _tensors(2)
    model = LogisticRegression(max_iter=2).fit(X, y)
    weights = model.W
    state = amp.STATE
    if outer_step:
        with amp.autocast():
            amp.scale_loss(weights.to_compute().sum()).backward()
        assert amp.unscale_grads(model)
        pending = state.unscaled.copy()
        steps = state.scaler.good_steps

    model.optim = Broken
    with pytest.raises(RuntimeError, match="interrupted optimizer"):
        model.fit(X, y)
    assert model.W is weights
    if outer_step:
        assert amp.STATE is state and state.loss_scaled
        assert state.unscaled == pending and not state.stepped
        assert state.scaler.good_steps == steps
        amp.update_scale()
    _assert_iteration_finished(amp)

    model.optim = SGD
    model.fit(X, y)
    assert model.n_iter_ == 2 and model.W is not weights
    _assert_iteration_finished(amp)


@pytest.mark.gpu
def test_successful_fit_preserves_amp_step(lunar, amp):
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _tensors(2)
    with amp.autocast():
        amp.scale_loss(lunar.Tensor([1.0], requires_grad=True).sum()).backward()
    state = amp.STATE
    LogisticRegression(max_iter=1).fit(X, y)
    assert amp.STATE is state and state.loss_scaled
    assert not state.unscaled and not state.stepped
    assert state.scaler.good_steps == 0
    amp.update_scale()


@pytest.mark.gpu
def test_ctrl_c_during_an_amp_step(lunar, amp):
    from lunarlearn.ml.linear import LogisticRegression
    from lunarlearn.nn.optim.optimizers import SGD

    class Stop(BaseException):
        """Like KeyboardInterrupt, but it does not stop pytest."""

    class Interrupted(SGD):
        def step(self, params):
            raise Stop

    X, y = _tensors(2)
    model = LogisticRegression(max_iter=2).fit(X, y)
    weights = model.W
    model.optim = Interrupted
    with pytest.raises(Stop):
        model.fit(X, y)
    assert model.W is weights
    _assert_iteration_finished(amp)
    model.optim = SGD
    assert model.fit(X, y).n_iter_ == 2


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-1002")
def test_pending_step_keeps_autocast_dtype(lunar, amp, monkeypatch):
    from lunarlearn.core import ops
    from lunarlearn.ml.linear import LogisticRegression

    X, y = _tensors(2)
    matmul = ops.matmul
    dtypes = []

    def record(*args, **kwargs):
        result = matmul(*args, **kwargs)
        dtypes.append(result.data.dtype)
        return result

    monkeypatch.setattr(ops, "matmul", record)
    with amp.autocast(dtype=np.float32):
        reference = LogisticRegression(max_iter=1).fit(X, y)
        assert dtypes == [np.float32]
        state = amp.STATE
        state.scaler.scale = 512
        amp.scale_loss(lunar.Tensor([1.0], requires_grad=True).sum()).backward()
        steps = state.scaler.good_steps
        model = LogisticRegression(max_iter=1).fit(X, y)
        assert dtypes == [np.float32, np.float32]
        assert amp.STATE is state and state.loss_scaled and state.compute_dtype == np.float32
        assert state.scaler.scale == 512 and state.scaler.good_steps == steps
        assert not state.unscaled and not state.stepped
        np.testing.assert_array_equal(_as_numpy(model.W), _as_numpy(reference.W))
        np.testing.assert_array_equal(_as_numpy(model.b), _as_numpy(reference.b))
    amp.update_scale()
