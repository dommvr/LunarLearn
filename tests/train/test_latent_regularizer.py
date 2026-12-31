"""InformationBottleneck as the only global penalty, next to local weight penalties (K-1038).

The training loss is L + KL(mu, logvar) + sum_w R_local(w). A torch loop builds it by
hand, so it does not depend on the way Trainer combines the terms.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.regularizers import L2, InformationBottleneck, MaxNorm
from lunarlearn.train.callbacks import EarlyStopping, ModelEMA
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch

_LR = 0.125
_BATCH = 3
_LAM = 0.2


class _OwnBottleneck(InformationBottleneck):
    """A user subclass must be handled like its base class."""


class _Encoder(Module):
    """Classify z = mu(x) + 0.5 * exp(logvar(x) / 2), a latent sample with fixed noise."""

    def __init__(self):
        super().__init__()
        self.mu = self.logvar = None  # Declared, so a state saved after a forward loads into a new model.
        self.to_mu, self.to_logvar, self.head = Dense(2), Dense(2), Dense(3)
        for layer, n_in in ((self.to_mu, 4), (self.to_logvar, 4), (self.head, 2)):
            layer.initialize((n_in,))

    def forward(self, x):
        self.mu, self.logvar = self.to_mu(x), self.to_logvar(x)
        return self.head(self.mu + 0.5 * ops.exp(0.5 * self.logvar))

    @property
    def weights(self):
        return [p for layer in (self.to_mu, self.to_logvar, self.head) for p in (layer.W, layer.b)]


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    # A rejected step must not leak scaler state into another test.
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


def _data(count):
    rng = np.random.default_rng(7)
    return rng.normal(size=(count, _BATCH, 4)), rng.integers(3, size=(count, _BATCH))


def _batches(count):
    return [(Tensor(x, dtype=backend.DTYPE), Tensor(y, dtype="int64")) for x, y in zip(*_data(count), strict=True)]


def _trainer(penalty, net=None):
    net = _Encoder() if net is None else net
    trainer = Trainer(net, SGD(learning_rate=_LR), CrossEntropy(eps=0))
    trainer.regularization(penalty)
    return trainer


def _set_local_penalties(net, scale=1.0):
    """Put L2 on the mu layer, on its weight and on the weight of the head."""
    net.to_mu.regularizer = L2(0.4 * scale)
    net.to_mu.W.regularizer = L2(0.1 * scale)
    net.head.W.regularizer = L2(0.3 * scale)


def _torch_weights(net):
    return [to_torch(p.data, requires_grad=False).double().requires_grad_() for p in net.weights]


def _torch_kl(mu, logvar):
    # KL(N(mu, exp(logvar)) || N(0, I)), summed over the batch and latent axes.
    return -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum()


def _torch_local(weights, mode):
    # The parameter penalty replaces that of its layer, or both add up. The mu bias
    # has only the layer penalty. The logvar layer and the head bias have none.
    on_mu = 0.1 if mode == "override" else 0.1 + 0.4
    return 0.5 * sum(lam * w.square().sum() for lam, w in ((on_mu, weights[0]), (0.4, weights[1]), (0.3, weights[4])))


def _check_training(cls, mode, accumulation, local, **tol):
    net = _Encoder()
    if local:
        _set_local_penalties(net)
    weights = _torch_weights(net)
    optimizer = torch.optim.SGD(weights, lr=_LR)

    count = 2 * accumulation + 1  # The last group is short when accumulation > 1.
    for i, (x, y) in enumerate(zip(*map(torch.from_numpy, _data(count)), strict=True)):
        mu, logvar = F.linear(x, *weights[:2]), F.linear(x, *weights[2:4])
        loss = F.cross_entropy(F.linear(mu + 0.5 * (0.5 * logvar).exp(), *weights[4:]), y)
        loss = loss + _LAM * _torch_kl(mu, logvar)
        if local:
            loss = loss + _torch_local(weights, mode)
        group_size = min(accumulation, count - i // accumulation * accumulation)
        (loss / group_size).backward()
        if (i + 1) % accumulation == 0 or i + 1 == count:
            optimizer.step()
            optimizer.zero_grad()

    penalty = cls(_LAM, combine_mode=mode)
    trainer = _trainer(penalty, net)
    trainer.gradient_options["accumulation_steps"] = accumulation
    trainer.train(_batches(count))
    assert trainer.trained_steps == 3
    assert trainer.regularizer is penalty
    for p, expected in zip(net.weights, weights, strict=True):
        assert_close_torch(p.data, expected, **tol)


@pytest.mark.parametrize("cls", [InformationBottleneck, _OwnBottleneck])
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("mode", ["override", "additive"])
@pytest.mark.parametrize("local", [False, True], ids=["global", "local"])
def test_training_matches_torch(lunar, local, mode, accumulation, cls):
    _check_training(cls, mode, accumulation, local, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
def test_training_with_amp_matches_torch(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1024)
    # Float16 compute on the GPU against a float64 loop.
    _check_training(InformationBottleneck, "additive", 2, True, rtol=1e-3, atol=2e-4)
    assert amp.STATE.scaler.scale == 1024


class _RecordingL2(L2):
    """Collect the weights whose penalty is computed."""

    def __init__(self, lam):
        super().__init__(lam)
        self.seen = []

    def loss(self, param):
        self.seen.append(param)
        return super().loss(param)


def test_local_penalties_run_once_and_skip_frozen_layers(lunar):
    net = _Encoder()
    net.to_mu.regularizer, net.head.regularizer = _RecordingL2(0.5), _RecordingL2(0.5)
    net.to_mu.frozen = True
    before = [p.data.copy() for p in net.weights[:2]]
    _trainer(InformationBottleneck(_LAM), net).train(_batches(2))
    assert net.to_mu.regularizer.seen == []
    assert [id(p) for p in net.head.regularizer.seen] == [id(net.head.W), id(net.head.b)] * 2
    for p, value in zip(net.weights[:2], before, strict=True):
        np.testing.assert_array_equal(p.data, value)


def test_layer_maxnorm_projects_once_per_step(lunar):
    calls = []

    class RecordingMaxNorm(MaxNorm):
        def project(self, param):
            calls.append(param)
            super().project(param)

    net = _Encoder()
    net.to_mu.regularizer = RecordingMaxNorm(0.01)
    trainer = _trainer(InformationBottleneck(_LAM), net)
    trainer.gradient_options["accumulation_steps"] = 2
    trainer.train(_batches(3))
    assert trainer.trained_steps == 2
    assert [id(p) for p in calls] == [id(net.to_mu.W), id(net.to_mu.b)] * 2
    # One vector per output unit lies on the ball, as the unconstrained rows are longer.
    np.testing.assert_allclose(np.sqrt((net.to_mu.W.data ** 2).sum(axis=1)), 0.01, rtol=1e-12)
    assert np.sqrt((net.head.W.data ** 2).sum(axis=1)).max() > 0.01


def test_resume_with_local_penalties(lunar, tmp_path):
    def build(lam, scale):
        penalty = InformationBottleneck(lam, combine_mode="additive")
        trainer = _trainer(penalty)
        _set_local_penalties(trainer.model, scale)
        return trainer, penalty

    original, penalty = build(_LAM, 1.0)
    original.train(_batches(1))
    # The saved entry is the penalty itself, as in files written before K-1038.
    assert original.regularizer is penalty
    assert original.state_dict()["regularizer"] == {"combine_mode": "additive", "lam": _LAM}
    path = tmp_path / "trainer.npz"
    lunarlearn.save(original, path)
    original.train(_batches(1), epochs=3)

    resumed, penalty = build(0.7, 0.5)
    resumed.load_state_dict(lunarlearn.load(path))
    assert resumed.regularizer is penalty and penalty.lam == _LAM
    resumed.train(_batches(1), epochs=3)
    assert resumed.trained_steps == original.trained_steps == 3
    for p, q in zip(resumed.model.weights, original.model.weights, strict=True):
        np.testing.assert_array_equal(p.data, q.data)


@pytest.mark.parametrize("mode", ["override", "additive"])
def test_direct_call_returns_only_kl(lunar, mode):
    net = _Encoder()
    _set_local_penalties(net)
    net(_batches(1)[0][0])
    expected = _LAM * _torch_kl(to_torch(net.mu.data), to_torch(net.logvar.data))
    actual = InformationBottleneck(_LAM, combine_mode=mode)(net)
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("missing", ["mu", "logvar"])
def test_missing_statistics_are_an_error(lunar, missing):
    class Incomplete(_Encoder):
        def forward(self, x):
            preds = super().forward(x)
            setattr(self, missing, None)
            return preds

    net = Incomplete()
    _set_local_penalties(net)
    message = r"InformationBottleneck requires both model\.mu and model\.logvar"
    with pytest.raises(ValueError, match=message):
        _trainer(InformationBottleneck(_LAM), net).train(_batches(1))
    net(_batches(1)[0][0])
    with pytest.raises(ValueError, match=message):
        InformationBottleneck(_LAM)(net)


# ============================================================================
# mu and logvar of the last batch are not part of the saved state (K-1039)
# ============================================================================

class _UndeclaredEncoder(_Encoder):
    """The statistics first appear in forward, as in the InformationBottleneck docstring."""

    def __init__(self):
        super().__init__()
        del self.mu, self.logvar


def _uneven_batches():
    """Two batches, the last one shorter, as in a loader without drop_last."""
    first, (x, y) = _batches(2)
    return [first, (x[:2], y[:2])]


def _check_same_weights(actual, expected):
    for p, q in zip(actual.weights, expected.weights, strict=True):
        np.testing.assert_array_equal(p.data, q.data)


@pytest.mark.parametrize("used", [False, True], ids=["new", "used"])
@pytest.mark.parametrize("old", [False, True], ids=["current", "older"])
@pytest.mark.xfail(strict=True, reason="K-1039")
def test_resume_without_declared_statistics(lunar, tmp_path, old, used):
    original = _trainer(InformationBottleneck(_LAM), _UndeclaredEncoder())
    original.train(_uneven_batches())
    state = original.state_dict()
    assert not state["model"].keys() & {"mu", "logvar"}
    if old:
        for name in ("mu", "logvar"):
            state["model"][name] = {"data": np.ones((2, 2)), "grad": None, "requires_grad": True}
    lunarlearn.save(state, tmp_path / "trainer.npz")
    original.train(_uneven_batches(), epochs=3)

    resumed = _trainer(InformationBottleneck(_LAM), _UndeclaredEncoder())
    if used:
        resumed.train(_batches(1))  # The last batch had 3 samples, not 2.
    resumed.load_state_dict(lunarlearn.load(tmp_path / "trainer.npz"))
    resumed.train(_uneven_batches(), epochs=3)
    assert resumed.trained_steps == original.trained_steps == 6
    _check_same_weights(resumed.model, original.model)


@pytest.mark.xfail(strict=True, reason="K-1039")
def test_early_stopping_restores_model_with_statistics(lunar):
    # Validation improves only in the first epoch, so later weights must be discarded.
    class Rising(EarlyStopping):
        def on_epoch_end(self, trainer, **logs):
            super().on_epoch_end(trainer, **{**logs, "val_loss": float(logs["epoch"])})

        def on_train_end(self, trainer, **logs):
            trainer.model(_batches(1)[0][0])  # Another batch size than in the snapshot.
            super().on_train_end(trainer, **logs)

    stopping = Rising(patience=2)
    trainer = _trainer(InformationBottleneck(_LAM), _UndeclaredEncoder())
    reference = _trainer(InformationBottleneck(_LAM), _UndeclaredEncoder())
    reference.model.load_state_dict(trainer.model.state_dict())
    trainer.register_callbacks(stopping)
    trainer.train(_uneven_batches(), _uneven_batches(), epochs=5)
    assert stopping.stopped_epoch == 2
    assert not stopping.best_weights.keys() & {"mu", "logvar"}
    reference.train(_uneven_batches())
    _check_same_weights(trainer.model, reference.model)

    fresh = _UndeclaredEncoder()
    fresh.load_state_dict(stopping.best_weights)
    _check_same_weights(fresh, reference.model)


@pytest.mark.xfail(strict=True, reason="K-1039")
def test_model_ema_with_statistics(lunar, tmp_path):
    ema = ModelEMA(0.5)
    trainer = _trainer(InformationBottleneck(_LAM), _UndeclaredEncoder())
    trainer.register_callbacks(ema)
    trainer.train(_uneven_batches(), _uneven_batches(), epochs=2)
    assert not ema.state_dict()["buffers"]
    lunarlearn.save(ema, tmp_path / "ema.npz")

    # Export the average to a new model, through the state of the trained one.
    with ema.average_weights(trainer.model):
        state = trainer.model.state_dict()
    fresh, restored = _UndeclaredEncoder(), ModelEMA(0.5)
    fresh.load_state_dict(state)
    restored.load_state_dict(lunarlearn.load(tmp_path / "ema.npz"))
    other = _UndeclaredEncoder()
    restored.copy_to(other)
    _check_same_weights(fresh, other)
    assert not np.array_equal(fresh.to_mu.W.data, trainer.model.to_mu.W.data)
