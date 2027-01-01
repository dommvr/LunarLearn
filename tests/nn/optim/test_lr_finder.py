"""Range tests against pre-search snapshots and a normalized exponential mean."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.batchnorm1d import BatchNorm1D
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.optim.lr_finder import LRFinder
from lunarlearn.nn.optim.optimizers import SGD, Adam
from tests.helpers import to_torch

# A NumPy scalar carries dtype through the geometric progression. This lets
# independent checks reach restoration and AMP cleanup despite K-352.
START = np.float64(0.001)


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_scaling_factor(16)


def _batches(values):
    return [(Tensor(np.array([[1., 2.], [3., -1.], [-1., 4.]])), v) for v in values]


def _loss(pred, value):
    return (pred ** 2).mean() + value


def _fixed(pred, value):
    # Keep a backward graph while prescribing the exact scalar loss.
    return pred.sum() * 0 + value


def _assert_rate(opt, before):
    assert type(opt.learning_rate) is type(before)
    np.testing.assert_array_equal(opt.learning_rate, before, strict=True)


def test_python_float_rate():
    opt = SGD(learning_rate=0.125)
    before = opt.learning_rate.copy()
    LRFinder(Sequential(Dense(1)), opt, _loss, _batches([1, 2])).find()
    _assert_rate(opt, before)


@pytest.mark.parametrize("training", [True, False])
def test_restore_model(training):
    bn = BatchNorm1D()
    model = Sequential(Dense(2), bn)
    opt = Adam()
    batches = _batches([1, 2, 3])
    model(batches[0][0])
    if not training:
        model.eval()
    weights = [p.data.copy() for p in model.parameters()]
    mean, var = bn.running_mean.copy(), bn.running_var.copy()
    rate = opt.learning_rate.copy()
    LRFinder(model, opt, _loss, batches, lr_min=START).find()
    for p, expected in zip(model.parameters(), weights, strict=True):
        np.testing.assert_array_equal(p.data, expected)
    np.testing.assert_array_equal(bn.running_mean, mean)
    np.testing.assert_array_equal(bn.running_var, var)
    assert all(m.training == training for m in model.modules())
    assert opt.t == 0 and opt.state == {}
    _assert_rate(opt, rate)


def test_restore_adam_moments():
    model, opt = Sequential(Dense(1)), Adam()
    batches = _batches([1, 1])
    _loss(model(batches[0][0]), 1).backward()
    opt.step(model.parameters())
    opt.zero_grad(model.parameters())
    before = {p: deepcopy(state) for p, state in opt.state.items()}
    assert before
    LRFinder(model, opt, _loss, batches, lr_min=START).find()
    assert opt.t == 1
    assert opt.state.keys() == before.keys()
    for p, state in before.items():
        np.testing.assert_equal(opt.state[p], state)


def test_lazy_next_forward():
    batches = _batches([1, 2, 3])
    rng = np.random.get_state()
    control = Sequential(Dense(2), BatchNorm1D())
    control(batches[0][0])
    np.random.set_state(rng)
    bn = BatchNorm1D()
    model, opt = Sequential(Dense(2), bn), Adam()
    rate = opt.learning_rate.copy()
    LRFinder(model, opt, _loss, batches, lr_min=START).find()
    model(batches[0][0])
    for p, expected in zip(model.parameters(), control.parameters(), strict=True):
        np.testing.assert_array_equal(p.data, expected.data)
    expected_bn = next(m for m in control.modules() if isinstance(m, BatchNorm1D))
    np.testing.assert_array_equal(bn.running_mean, expected_bn.running_mean)
    np.testing.assert_array_equal(bn.running_var, expected_bn.running_var)
    assert opt.t == 0 and not opt.state
    assert all(m.training for m in model.modules())
    _assert_rate(opt, rate)


def test_trial_continues_adam_moments():
    # Review F3.24N-C: moments copied with the model stay bound to the trial
    # parameters (local K-272), so the first trial step continues them as torch does.
    model, opt = Sequential(Dense(1)), Adam(learning_rate=0.1)
    batches = _batches([0, 0])
    x = batches[0][0]
    model(x)
    w0, b0 = (p.data.copy() for p in model.parameters())
    _loss(model(x), 0).backward()
    opt.step(model.parameters())
    opt.zero_grad(model.parameters())
    finder = LRFinder(model, opt, _loss, batches, lr_min=START, num_iters=2, beta=0, check_grad=False)
    finder.find()

    w, b = (torch.tensor(a, requires_grad=True) for a in (w0, b0))
    ref = torch.optim.Adam([w, b], lr=0.1)
    tx = torch.tensor(x.data)

    def ref_loss():
        return ((tx @ w.T + b) ** 2).mean()

    for lr in (0.1, float(START)):
        ref.param_groups[0]["lr"] = lr
        ref.zero_grad()
        ref_loss().backward()
        ref.step()
    np.testing.assert_allclose(finder.history["loss"][1], ref_loss().item(), rtol=1e-10)


def _search(values, **kwargs):
    finder = LRFinder(Sequential(Dense(1)), SGD(), _fixed, _batches(values),
                      lr_min=START, lr_max=1., **kwargs)
    finder.find()
    return finder


def test_grid_suggestion_and_reset():
    finder = _search([4, 2, 1, 3, 5], num_iters=4, beta=0, check_grad=False)
    grid = np.geomspace(START, 1., 4, endpoint=False)
    np.testing.assert_allclose(finder.history["lr"], grid, rtol=1e-12)
    assert finder.suggested() == pytest.approx(grid[2] / 10)
    assert finder.suggested(0.5) == pytest.approx(grid[2] / 2)
    finder.reset_state()
    assert finder.history == {"lr": [], "loss": []}
    assert finder.smooth_loss == finder.grad_norm == 0
    assert finder.best_loss == float("inf")


def test_bias_corrected_history():
    values = [4, 1, 2, 3]
    finder = _search(values, beta=0.75)
    expected = [np.average(values[:n], weights=0.75 ** np.arange(n - 1, -1, -1))
                for n in range(1, len(values) + 1)]
    np.testing.assert_allclose(finder.history["loss"], expected, rtol=1e-12)
    assert finder.suggested(1.) == pytest.approx(np.geomspace(START, 1., 4, endpoint=False)[2])
    assert finder.smooth_loss == pytest.approx(expected[-1])
    assert finder.best_loss == pytest.approx(min(expected))


def test_loss_threshold():
    finder = _search([2, 1, 2, 8, 1], beta=0, increase_threshold=2)
    assert finder.history["loss"] == [2, 1, 2]
    assert len(finder.history["lr"]) == 3


def test_zero_minimum():
    assert _search([0, 0, 1], beta=0).history["loss"] == [0, 0]


@pytest.mark.parametrize("enabled", [
    pytest.param(True), False,
])
def test_gradient_threshold(enabled):
    def steep(pred, slope):
        return 1 + slope * (pred - pred.detach()).sum()

    finder = LRFinder(Sequential(Dense(1)), SGD(), steep, _batches([1, 10, 1]),
                      lr_min=START, check_grad=enabled, grad_increase_threshold=3)
    finder.find()
    assert len(finder.history["lr"]) == (1 if enabled else 3)


@pytest.fixture
def gpu_amp(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)


@pytest.mark.gpu
def test_inf_cleanup(gpu_amp):
    finder = _search([float("inf")])
    assert not finder.history["lr"]
    with amp.autocast(enabled=False):
        assert amp.scale_loss(Tensor(3.)).data.item() == 3


@pytest.mark.gpu
def test_scale_update_per_step(gpu_amp):
    amp.STATE.scaler.step = 2
    finder = LRFinder(Sequential(Dense(1)), SGD(), _loss, _batches([1, 2]),
                      lr_min=np.float32(START), with_amp=True)
    finder.find()
    assert amp.STATE.scaler.good_steps == 2
    assert amp.STATE.scaler.scale == 16 * amp.STATE.scaler.scale_factor


def test_snapshot_at_find_entry():
    layer, opt = Dense(1), SGD()
    layer.initialize((2,))
    finder = LRFinder(Sequential(layer), opt, _loss, _batches([1]), lr_min=START)
    layer.W.data.fill(0.125)
    opt.learning_rate[...] = 0.25
    before, rate = layer.W.data.copy(), opt.learning_rate.copy()
    finder.find()
    np.testing.assert_array_equal(layer.W.data, before)
    _assert_rate(opt, rate)


@pytest.mark.gpu
def test_gradient_threshold_after_unscale(gpu_amp):
    # Review F3.24N-C (K-558): the scale doubles after each step, so only the
    # unscaled norm of this constant gradient stays below 1.5 times the first one.
    amp.STATE.scaler.step = 1

    def steep(pred, slope):
        return 1 + slope * (pred - pred.detach()).sum()

    finder = LRFinder(Sequential(Dense(1)), SGD(), steep, _batches([1, 1, 1]),
                      lr_min=np.float32(START), with_amp=True, grad_increase_threshold=1.5)
    finder.find()
    assert amp.STATE.scaler.scale == 16 * 2 ** 3
    assert len(finder.history["lr"]) == 3


def test_check_grad_ignores_frozen_growth():
    body, head = Dense(2), Dense(1)
    model = Sequential(body, head)
    model(_batches([0])[0][0])
    body.frozen = True
    head.b.frozen = True
    finder = LRFinder(model, SGD(), _loss, _batches([0]))
    head.W.grad = np.array([[3., -4.]])
    head.b.grad = np.array([[10.]])
    for scale in (1., 1e5):
        body.W.grad = np.full_like(body.W.data, scale)
        assert finder._check_grad(model)
        assert finder.grad_norm == pytest.approx(np.linalg.norm(head.W.grad))


# =====================================================================
# Activity penalties in the sweep (K-638, D-136 point 2)
# =====================================================================
# The sweep adds the penalties of each forward to the loss before
# _check_loss and loss scaling, as Trainer does. With a zero main loss and
# beta = 0 every history entry is the penalty itself.

_LAM = 0.5
_RATES = dict(lr_min=0.25, lr_max=4., num_iters=4)


def _activity_model():
    """Dense(4, tanh) with Activity(l2) and a Dense(1) head, with fixed weights."""
    from lunarlearn.core.backend import backend
    from lunarlearn.nn import regularizers as reg

    hidden, head = Dense(4, activation="tanh"), Dense(1)
    hidden.initialize((2,))
    head.initialize((4,))
    rng = np.random.default_rng(42)
    initial = [rng.normal(scale=0.5, size=p.shape) for p in (hidden.W, hidden.b, head.W, head.b)]
    for p, value in zip((hidden.W, hidden.b, head.W, head.b), initial, strict=True):
        p.data[...] = backend.xp.asarray(value)
    hidden.activity_regularizer = reg.Activity(_LAM, mode="l2")
    return Sequential(hidden, head), initial


def _torch_penalty_losses(initial, steps):
    """SGD on 0.5 * mean(tanh(x W^T + b)^2) with the grid of the sweep."""
    w, b = (torch.tensor(value, requires_grad=True) for value in initial[:2])
    optimizer = torch.optim.SGD([w, b], lr=_RATES["lr_min"])
    x = to_torch(_batches([0])[0][0].data).double()
    losses = []
    for lr in np.geomspace(_RATES["lr_min"], _RATES["lr_max"], _RATES["num_iters"], endpoint=False)[:steps]:
        optimizer.param_groups[0]["lr"] = float(lr)
        optimizer.zero_grad()
        loss = _LAM * torch.tanh(x @ w.T + b.flatten()).square().mean()
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return losses


@pytest.fixture
def trial_models(monkeypatch):
    # The trial copy is local to find(), so record it on the way into _sweep.
    models = []
    sweep = LRFinder._sweep

    def record(self, model, optimizer, batches):
        models.append(model)
        return sweep(self, model, optimizer, batches)

    monkeypatch.setattr(LRFinder, "_sweep", record)
    return models


@pytest.mark.parametrize("stale", [False, True])
def test_activity_penalty_in_history(trial_models, stale):
    model, initial = _activity_model()
    if stale:
        # A training forward before find leaves a penalty on the original,
        # which the copy must not add to its first loss.
        model(Tensor(np.array([[4., -3.], [2., 2.]])))
    finder = LRFinder(model, SGD(), _fixed, _batches([0] * 4), beta=0, check_grad=False, **_RATES)
    finder.find()
    np.testing.assert_allclose(finder.history["loss"], _torch_penalty_losses(initial, 4), rtol=1e-10)
    np.testing.assert_allclose(finder.history["lr"], np.geomspace(0.25, 4., 4, endpoint=False), rtol=1e-12)
    trial, = trial_models
    assert trial.pop_activity_penalties() == []
    if not stale:
        assert model.pop_activity_penalties() == []


def test_checkpointed_penalty_in_history(trial_models):
    from lunarlearn.nn.layers import CheckpointBlock

    model, initial = _activity_model()
    model = Sequential(CheckpointBlock(model))
    finder = LRFinder(model, SGD(), _fixed, _batches([0] * 4), beta=0, check_grad=False, **_RATES)
    finder.find()
    np.testing.assert_allclose(finder.history["loss"], _torch_penalty_losses(initial, 4), rtol=1e-10)
    trial, = trial_models
    assert trial.pop_activity_penalties() == model.pop_activity_penalties() == []


def _steep(pred, slope):
    return 1 + slope * (pred - pred.detach()).sum()


def _raise_on_none(pred, value):
    if value is None:
        raise RuntimeError("loss failed")
    return _fixed(pred, value)


@pytest.mark.parametrize("stop", ["loss", "grad", "error"])
def test_interrupted_sweep_discards_penalties(trial_models, stop):
    model, _ = _activity_model()
    loss_fn, values, kwargs = {
        "loss": (_fixed, [0, 0, float("inf"), 0], {}),
        "grad": (_steep, [1, 1e4, 1, 1], dict(check_grad=True, grad_increase_threshold=3)),
        "error": (_raise_on_none, [0, None, 0, 0], {}),
    }[stop]
    finder = LRFinder(model, SGD(), loss_fn, _batches(values), beta=0, **{"check_grad": False, **kwargs}, **_RATES)
    if stop == "error":
        with pytest.raises(RuntimeError, match="loss failed"):
            finder.find()
    else:
        finder.find()
    assert len(finder.history["loss"]) < 4
    trial, = trial_models
    assert trial.pop_activity_penalties() == []
    assert model.pop_activity_penalties() == []


@pytest.mark.gpu
def test_activity_penalty_in_history_amp(gpu_amp, gpu):
    # A penalty added after scale_loss would get 1/S of its gradient (S = 16).
    model, initial = _activity_model()
    finder = LRFinder(model, SGD(), _fixed, _batches([0] * 4), beta=0, check_grad=False,
                      with_amp=True, **_RATES)
    finder.find()
    assert isinstance(model.parameters()[0].data, gpu.ndarray)
    np.testing.assert_allclose(finder.history["loss"], _torch_penalty_losses(initial, 4), rtol=1e-3, atol=2e-4)
