"""Callback contracts at epoch boundaries and numerical checks of master weights."""

import gc
import weakref
from functools import partial

import numpy as np
import pytest
import torch

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor import ops
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm, Conv2D, Dense, Dropout
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.normalization import WeightNorm
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.train import callbacks
from lunarlearn.train.callbacks import EarlyStopping, ModelCheckpoint, gradient_check
from lunarlearn.train.finetuning import add_adapter, add_prompt, apply_bitfit, apply_lora
from lunarlearn.train.models.nlp import GPT2
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, numeric_grad


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


def _setup(dropout=False):
    backend.set_seed(41)
    x = np.arange(24, dtype=backend.DTYPE).reshape(8, 3) / 24
    loader = DataLoader(ArrayDataset(x, np.arange(8) % 2), batch_size=4, shuffle=False)
    model = Sequential(Dropout(keep_prob=0.5), Dense(2)) if dropout else Sequential(Dense(2))
    return Trainer(model, SGD(learning_rate=0.2), CrossEntropy()), loader


def _weights(model):
    return {name: p.data.copy() for name, p in model.named_parameters()}


def _assert_weights(model, expected):
    actual = _weights(model)
    assert actual.keys() == expected.keys()
    for name in actual:
        backend.xp.testing.assert_array_equal(actual[name], expected[name])


def test_callback_base():
    base = callbacks.Callback()
    assert isinstance(EarlyStopping(), callbacks.Callback)
    assert issubclass(ModelCheckpoint, callbacks.Callback)
    trainer, _ = _setup()
    for name in ("on_train_start", "on_epoch_start", "on_batch_start",
                 "on_batch_end", "on_epoch_end", "on_train_end"):
        assert getattr(base, name)(trainer, example=1) is None


@pytest.mark.parametrize("cls,args", [(EarlyStopping, ()), (ModelCheckpoint, ("unused.npz",))])
def test_invalid_mode(cls, args):
    with pytest.raises(ValueError):
        cls(*args, mode="sideways")


def _epochs(scores, mode, patience, delta):
    # Count the distance from the last significant improvement.
    best = 0
    for epoch in range(1, len(scores)):
        gain = scores[epoch] - scores[best]
        if (gain if mode == "max" else -gain) > delta:
            best = epoch
        elif epoch - best >= patience:
            return best, epoch
    return best, len(scores) - 1


@pytest.mark.parametrize("restore", [True, False])
@pytest.mark.parametrize("mode,patience,delta,scores", [
    ("min", 0, 0, [4, 3, 3, 2]),
    ("max", 0, 0, [0.25, 0.5, 0.375, 1]),
    ("min", 1, 0.5, [3, 2, 1.5, 0]),
    ("max", 1, 0.125, [0.25, 0.5, 0.5625, 1]),
    ("min", 2, 0, [4, 5, 3, 4, 4, 1]),
    ("max", 2, 0.125, [0, 0.125, 0.25, 0.375, 0.25, 1]),
    ("min", 2, 0.5, [3, 2, 1.75]),
    ("max", 2, 0, [0.5, 0.75, 0.25]),
])
def test_early_stopping(monkeypatch, mode, patience, delta, scores, restore):
    # K-286 also masks K-606 (saving and restoring the best weights).
    trainer, loader = _setup()
    monitor = "val_loss" if mode == "min" else "val_acc"
    callback = EarlyStopping(monitor, mode, patience, delta, restore_best_weights=restore)
    trainer.register_callbacks(callback)
    snapshots = []

    def evaluate(*args, **kwargs):
        score = scores[len(snapshots)]
        snapshots.append(_weights(trainer.model))
        return (score, 0.0) if mode == "min" else (1.0, score)

    monkeypatch.setattr(trainer, "evaluate", evaluate)
    best, last = _epochs(scores, mode, patience, delta)
    trainer.train(loader, loader, epochs=len(scores))
    assert trainer.trained_epochs == len(trainer.history.records) == len(snapshots) == last + 1
    _assert_weights(trainer.model, snapshots[best if restore else last])


@pytest.mark.parametrize("logs", [{}, {"val_loss": None}])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_missing_metric(tmp_path, logs, checkpoint):
    # After dispatch is fixed, K-606 and K-607 still affect missing metrics.
    path = tmp_path / "empty.npz"
    trainer, _ = _setup()
    trainer.stop_training = False
    callback = ModelCheckpoint(str(path)) if checkpoint else EarlyStopping(patience=0)
    with pytest.warns(Warning):
        callback.on_epoch_end(trainer, epoch=0, **logs)
    assert not trainer.stop_training
    assert not path.exists()


@pytest.mark.parametrize("mode,best_only,period,expected", [
    ("min", True, 1, [0, 2]),
    ("max", True, 1, [0, 1, 4]),
    ("min", False, 2, [1, 3]),
    ("max", False, 2, [1, 3]),
    ("max", False, 1, [0, 1, 2, 3, 4]),
])
def test_checkpoint(tmp_path, monkeypatch, mode, best_only, period, expected):
    # K-286 masks K-607 (the two save policies currently overlap).
    trainer, loader = _setup()
    path = tmp_path / "state.npz"
    probe, _ = next(iter(loader))
    scores = iter([0.5, 0.75, 0.25, 0.25, 1.0])
    monitor = "val_loss" if mode == "min" else "val_acc"
    saved = []

    def evaluate(*args, **kwargs):
        return (next(scores), 0.0) if mode == "min" else (1.0, next(scores))

    class Inspect(ModelCheckpoint):
        def on_epoch_end(self, trainer, **logs):
            with backend.no_grad():
                output = trainer.model(probe).data.copy()
            super().on_epoch_end(trainer, **logs)
            if path.exists():
                state = lunarlearn.load(path)
                path.unlink()  # Detect each write independently of filesystem timestamps.
                restored = Sequential(Dense(2))
                restored.load_state_dict(state.get("model", state))
                with backend.no_grad():
                    np.testing.assert_array_equal(restored(probe).data, output)
                saved.append(logs["epoch"])

    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.register_callbacks(Inspect(str(path), monitor, mode, best_only, period))
    # Periodic saves must ignore both improvements and missing metrics.
    trainer.train(loader, loader if best_only or mode == "max" else None, epochs=5)
    assert saved == expected


@pytest.mark.gpu
def test_dropout_early_stopping(gpu):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    reference, loader = _setup(dropout=True)
    reference.train(loader, epochs=3)
    trainer, loader = _setup(dropout=True)
    trainer.register_callbacks(EarlyStopping(monitor="loss", patience=5, restore_best_weights=False))
    trainer.train(loader, epochs=3)
    assert trainer.trained_epochs == 3
    _assert_weights(trainer.model, _weights(reference.model))


@pytest.mark.gpu
def test_dropout_checkpoint(gpu, tmp_path):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    path = tmp_path / "dropout.npz"

    def build():
        trainer, loader = _setup(dropout=True)
        trainer.register_callbacks(ModelCheckpoint(str(path), save_best_only=False))
        return trainer, loader

    # A trainer snapshot reseeds CuPy. Both paths must checkpoint at epoch 0.
    reference, loader = build()
    reference.train(loader, epochs=3)
    trainer, loader = build()
    trainer.train(loader, epochs=1)
    state = lunarlearn.load(path)
    if "model" in state:
        trainer, loader = build()
        trainer.model(next(iter(loader))[0])
        trainer.load_state_dict(state)
    else:
        trainer.model.load_state_dict(state)
    trainer.train(loader, epochs=3)
    _assert_weights(trainer.model, _weights(reference.model))


def _loss(pred, y):
    return ops.mean((pred - y) ** 2)


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("broken", [False, True])
def test_gradient_check(monkeypatch, conv, broken):
    layer = Conv2D(1, 2, w_init="he") if conv else Dense(2)
    model = Sequential(layer)
    x = Tensor(np.linspace(0.1, 1, 18).reshape((2, 1, 3, 3) if conv else (6, 3)))
    y = Tensor(np.full(model(x).shape, -1.0))
    params = list(model.parameters())
    for p in params:
        assert p.data.dtype == np.float64
        p.data.fill(0.25)
    weights = _weights(model)

    def objective(*values):
        with backend.no_grad():
            for p, value in zip(params, values, strict=True):
                p.data[...] = value
            return _loss(model(x), y).data.item()

    expected = numeric_grad(objective, *(p.data for p in params))
    objective(*weights.values())
    if broken:
        mean = ops.mean

        def wrong_mean(*args, **kwargs):
            result = mean(*args, **kwargs)
            backward = result._backward
            result._backward = lambda grad: backward(1.1 * grad)
            return result

        monkeypatch.setattr(ops, "mean", wrong_mean)
        model.eval()

    model.zero_grad()
    _loss(model(x), y).backward()
    for p, grad in zip(params, expected, strict=True):
        np.testing.assert_allclose(p.grad, grad * (1.1 if broken else 1), rtol=1e-7)
    params[0].grad = None
    params[1].grad.fill(7)
    modes = [module.training for module in model.modules()]
    options = dict(epsilon=2e-5, tolerance=1e-7, num_checks=3) if conv else {}
    result = gradient_check(model, x, y, _loss, **options)
    _assert_weights(model, weights)
    assert params[0].grad is None
    np.testing.assert_array_equal(params[1].grad, np.full(params[1].shape, 7.0))
    assert [module.training for module in model.modules()] == modes
    assert result is (not broken)


# Interruptions and repeated calls


@pytest.mark.parametrize("where", ["batch", "validation"])
def test_exception_skips_end_events(monkeypatch, where):
    trainer, loader = _setup()
    events = []

    class Record(callbacks.Callback):
        def on_train_start(self, trainer, **logs):
            events.append("start")

        def on_epoch_end(self, trainer, **logs):
            events.append(logs["epoch"])

        def on_train_end(self, trainer, **logs):
            events.append("end")

    def interrupt(*args, **kwargs):
        if trainer.trained_epochs == 1 and kwargs.get("batch", 1) == 1:
            raise RuntimeError("interrupted")
        return 1.0, 0.0

    trainer.register_callbacks([Record()])
    with monkeypatch.context() as patch:
        if where == "batch":
            patch.setitem(trainer.hooks, "on_batch_end", [interrupt])
        else:
            patch.setattr(trainer, "evaluate", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            trainer.train(loader, loader, epochs=3)
    # The epoch in progress is not recorded (D-069) and training did not end normally.
    assert events == ["start", 0]
    assert len(trainer.history.records) == 1
    trainer.train(loader, loader, epochs=3)
    assert events == ["start", 0, "start", 1, 2, "end"]


def test_early_stopping_restarts_for_each_train(monkeypatch):
    trainer, loader = _setup()
    callback = EarlyStopping(patience=2)
    trainer.register_callbacks(callback)
    snapshots = []
    # The first call ends with one miss. Every later score is worse than its best.
    scores = [0.5, 1.0, 4.0, 5.0, 3.0, 3.5, 3.0, 0.0]

    def evaluate(*args, **kwargs):
        snapshots.append(_weights(trainer.model))
        return scores[len(snapshots) - 1], 0.0

    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.train(loader, loader, epochs=2)
    _assert_weights(trainer.model, snapshots[0])
    trainer.train(loader, loader, epochs=8)
    assert trainer.trained_epochs == 7
    assert callback.stopped_epoch == 6
    _assert_weights(trainer.model, snapshots[4])


# Contents of saved states


def _leaves(state):
    if isinstance(state, dict):
        for value in state.values():
            yield from _leaves(value)
    else:
        yield state


@pytest.fixture
def without_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("accumulation", [1, 3])
def test_best_state_has_buffers_but_no_graph(monkeypatch, without_gc, accumulation):
    _, loader = _setup()
    model = Sequential(Dense(4, activation="tanh"), BatchNorm(0), Dense(2))
    trainer = Trainer(model, SGD(learning_rate=0.2), CrossEntropy())
    trainer.gradient_options["accumulation_steps"] = accumulation
    callback = EarlyStopping(patience=5)
    trainer.register_callbacks(callback)
    probe, _ = next(iter(loader))
    loss_fn, graph, outputs = trainer.loss_fn, [], []

    def predict():
        model.eval()
        with backend.no_grad():
            result = model(probe).data.copy()
        model.train()
        return result

    def tracked_loss(pred, y):
        loss = loss_fn(pred, y)
        graph.extend([weakref.ref(pred), weakref.ref(loss)])
        return loss

    def evaluate(*args, **kwargs):
        outputs.append(predict())
        return [2.0, 1.0, 3.0][len(outputs) - 1], 0.0

    monkeypatch.setattr(trainer, "loss_fn", tracked_loss)
    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.train(loader, loader, epochs=3)
    assert len(graph) == 12
    assert all(ref() is None for ref in graph)
    assert not any(isinstance(value, Tensor) for value in _leaves(callback.best_weights))
    for name in ("0", "1", "2"):
        for field in ("W", "b"):
            assert callback.best_weights[name][field]["master_grad"] is None
    # Evaluation uses the running statistics, so restoring weights alone is not enough.
    np.testing.assert_array_equal(predict(), outputs[1])


def test_checkpoint_resumes_training(tmp_path):
    path = tmp_path / "trainer.npz"

    def build():
        _, loader = _setup()
        return Trainer(Sequential(Dense(2)), Adam(learning_rate=0.1), CrossEntropy()), loader

    reference, loader = build()
    reference.train(loader, epochs=4)
    trainer, loader = build()
    trainer.register_callbacks(ModelCheckpoint(path, save_best_only=False, period=2))
    trainer.train(loader, epochs=3)

    probe, _ = next(iter(loader))
    model = Sequential(Dense(2))
    assert ModelCheckpoint.load(path, model) == 2
    resumed, _ = build()
    resumed.model(probe)
    resumed.load_state_dict(lunarlearn.load(path))
    np.testing.assert_array_equal(model(probe).data, resumed.model(probe).data)
    # Adam moments and the step count must continue from epoch 2.
    resumed.train(loader, epochs=4)
    assert resumed.trained_steps == reference.trained_steps == 8
    _assert_weights(resumed.model, _weights(reference.model))


@pytest.mark.gpu
def test_best_snapshot_keeps_dropout_stream(gpu, monkeypatch):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    reference, loader = _setup(dropout=True)
    reference.train(loader, epochs=3)
    trainer, loader = _setup(dropout=True)
    scores = iter([3.0, 2.0, 1.0])
    monkeypatch.setattr(trainer, "evaluate", lambda *args, **kwargs: (next(scores), 0.0))
    trainer.register_callbacks(EarlyStopping())
    trainer.train(loader, loader, epochs=3)
    # Each epoch saves a snapshot. A trainer snapshot would reseed CuPy and change the masks.
    _assert_weights(trainer.model, _weights(reference.model))


@pytest.mark.gpu
@pytest.mark.parametrize("seed", range(4))
def test_callbacks_with_rejected_amp_steps(gpu, tmp_path, monkeypatch, seed):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    rng = np.random.default_rng(seed)
    scores = (rng.integers(9, size=8) / 4).tolist()
    patience, delta = seed % 3, 0.25 * (seed % 2)
    trainer, loader = _setup()
    path = tmp_path / "best.npz"
    snapshots, saved = [], []

    def batches():
        for i, (x, y) in enumerate(loader):
            # Values above 65504 overflow float16, so every even epoch rejects its first step.
            yield (x * 1e6 if i == 0 and trainer.trained_epochs % 2 == 0 else x), y

    class Epochs:
        def __iter__(self):
            return batches()

    class Inspect(ModelCheckpoint):
        def on_epoch_end(self, trainer, **logs):
            super().on_epoch_end(trainer, **logs)
            if path.exists():
                state = lunarlearn.load(path)
                path.unlink()
                assert state["trained_steps"] == trainer.trained_steps
                assert state["amp_scaler"]["scale"] == amp.STATE.scaler.scale
                np.testing.assert_array_equal(state["model"]["0"]["W"]["master_data"], snapshots[-1]["0.W"].get())
                saved.append(logs["epoch"])

    def evaluate(*args, **kwargs):
        snapshots.append(_weights(trainer.model))
        return scores[len(snapshots) - 1], 0.0

    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.register_callbacks([EarlyStopping(patience=patience, min_delta=delta), Inspect(path)])
    trainer.train(Epochs(), loader, epochs=len(scores))
    best, last = _epochs(scores, "min", patience, delta)
    assert trainer.trained_epochs == last + 1
    assert trainer.trained_steps == 2 * (last + 1) - (last // 2 + 1)
    _assert_weights(trainer.model, snapshots[best])
    assert saved == [i for i in range(last + 1) if scores[i] < min(scores[:i], default=np.inf)]


# Gradient checker cleanup and options


@pytest.mark.parametrize("fails", [False, True])
def test_gradient_check_restores_mixed_modes(fails):
    # Dropout in training mode would make the two losses use different masks.
    model = Sequential(Dense(3, activation="tanh"), Dropout(keep_prob=0.5), Dense(2))
    x, y = Tensor(np.linspace(-1, 1, 12).reshape(4, 3)), Tensor(np.ones((4, 2)))
    model(x)
    model.train()
    model._layers[2].eval()
    modes = [module.training for module in model.modules()]
    weights = _weights(model)
    for p in model.parameters():
        p.grad = np.full(p.shape, 7.0)
    calls = 0

    def loss_fn(pred, target):
        nonlocal calls
        calls += 1
        if fails and calls == 3:
            # The first call is analytical. The third has one weight at w - epsilon.
            raise RuntimeError("broken loss")
        return _loss(pred, target)

    if fails:
        with pytest.raises(RuntimeError, match="broken loss"):
            gradient_check(model, x, y, loss_fn)
    else:
        assert gradient_check(model, x, y, loss_fn, tolerance=1e-5)
    _assert_weights(model, weights)
    assert [module.training for module in model.modules()] == modes
    for p in model.parameters():
        np.testing.assert_array_equal(p.grad, np.full(p.shape, 7.0))


def test_gradient_check_skips_untracked_parameters():
    model = Sequential(Dense(2))
    x, y = Tensor(np.linspace(0.1, 1, 12).reshape(4, 3)), Tensor(np.full((4, 2), 5.0))
    model(x)
    weight = model._layers[0].W
    weight.requires_grad = False
    weight.master.requires_grad_(False)
    assert gradient_check(model, x, y, _loss)
    assert weight.grad is None


@pytest.mark.parametrize("options", [{"epsilon": 0}, {"epsilon": -1e-5}, {"num_checks": 0}])
def test_gradient_check_rejects_invalid_options(options):
    x = Tensor(np.ones((2, 3)))
    with pytest.raises(ValueError, match="epsilon and num_checks"):
        gradient_check(Sequential(Dense(2)), x, x, _loss, **options)


@pytest.mark.parametrize("period", [0, -1])
def test_checkpoint_rejects_invalid_period(period):
    with pytest.raises(ValueError, match="period"):
        ModelCheckpoint("unused.npz", save_best_only=False, period=period)


# D-132: scores are in minimization order. Negate them for maximization.
_SCORE_SERIES = [
    pytest.param([np.nan, 3, 2, 1], id="first"),
    pytest.param([3, 4, np.nan, 2], id="middle"),
    pytest.param([3, 2, np.nan, np.nan], id="last"),
    pytest.param([np.nan] * 4, id="all"),
    pytest.param([np.inf, 3, 2, 1], id="infinite"),
]


def _improvements(scores):
    # Compare against every earlier usable score, independently of callback state.
    return [
        i for i, score in enumerate(scores)
        if not np.isnan(score) and all(np.isnan(old) or score < old for old in scores[:i])
    ]


@pytest.mark.parametrize("scores", _SCORE_SERIES)
@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("patience", [1, 2])
@pytest.mark.parametrize("restore", [True, False])
def test_early_stopping_nan(monkeypatch, scores, mode, patience, restore):
    trainer, loader = _setup()
    callback = EarlyStopping(mode=mode, patience=patience, restore_best_weights=restore)
    trainer.register_callbacks(callback)
    snapshots = []

    def evaluate(*args, **kwargs):
        score = scores[len(snapshots)]
        snapshots.append(_weights(trainer.model))
        return (score if mode == "min" else -score), 0.0

    improvements = _improvements(scores)
    best = None
    for last in range(len(scores)):
        if last in improvements:
            best = last
        misses = last + 1 if best is None else last - best
        if misses >= patience:
            break

    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.train(loader, loader, epochs=len(scores))
    assert trainer.trained_epochs == len(snapshots) == last + 1
    assert trainer.stop_training == (misses >= patience)
    assert callback.wait == misses
    if best is None:
        assert callback.best is callback.best_weights is None
    else:
        assert callback.best == (scores[best] if mode == "min" else -scores[best])
    _assert_weights(trainer.model, snapshots[best if restore and best is not None else last])


@pytest.mark.parametrize("scores", _SCORE_SERIES)
@pytest.mark.parametrize("mode", ["min", "max"])
def test_checkpoint_nan(tmp_path, scores, mode):
    trainer, loader = _setup()
    path = tmp_path / "best.npz"
    checkpoint = ModelCheckpoint(path, mode=mode)
    trainer.train(loader)
    saved = []
    for epoch, score in enumerate(scores):
        checkpoint.on_epoch_end(trainer, epoch=epoch, val_loss=score if mode == "min" else -score)
        if path.exists():
            saved.append(epoch)
            path.unlink()
    assert saved == _improvements(scores)
    if not saved:
        assert checkpoint.best is None


def test_periodic_checkpoint_nan(tmp_path):
    trainer, loader = _setup()
    trainer.train(loader)
    path = tmp_path / "periodic.npz"
    checkpoint = ModelCheckpoint(path, save_best_only=False, period=2)
    for epoch in range(4):
        checkpoint.on_epoch_end(trainer, epoch=epoch, val_loss=np.nan)
        assert path.exists() == (epoch % 2 == 1)
        if path.exists():
            path.unlink()


def test_nan_loss_after_skipped_batch():
    trainer, loader = _setup()
    assert trainer.gradient_options["nan_inf_policy"] == "skip"
    snapshots = []

    def corrupt_first_batch(trainer, epoch, batch, X, **logs):
        if epoch == batch == 0:
            X.data.fill(np.nan)

    def remember(trainer, **logs):
        snapshots.append(_weights(trainer.model))

    trainer.register_hook("on_batch_start", corrupt_first_batch)
    trainer.register_hook("on_epoch_end", remember)
    trainer.register_callbacks(EarlyStopping(monitor="loss", patience=2))
    trainer.train(loader, epochs=5)
    losses = [record["loss"] for record in trainer.history.records]
    assert np.isnan(losses[0])
    assert np.isfinite(losses[1:]).all()
    assert trainer.trained_steps == 2 * len(losses) - 1
    _assert_weights(trainer.model, snapshots[np.nanargmin(losses)])


@pytest.mark.parametrize("gap", [1.0, 5000.0])
def test_gradient_check_roundoff(gap):
    model, x, y, loss_fn = _small_gradient_mlp(gap)
    np.random.seed(42)
    assert gradient_check(model, x, y, loss_fn) is True


def _small_gradient_mlp(gap):
    hidden, output = Dense(1, activation="tanh"), Dense(2)
    model = Sequential(hidden, output)
    x, y = Tensor([[1.0]]), Tensor([0], dtype="int64")
    model(x)
    hidden.W.data.fill(1)
    hidden.b.data.fill(0)
    # A small output weight gives a tiny hidden gradient even at large loss.
    output.W.data[:] = [[1e-6], [0.0]]
    output.b.data[:] = [[0.0, gap]]
    loss_fn = CrossEntropy(eps=0)
    loss = loss_fn(model(x), y)
    loss.backward()

    w, b, v, c = [
        torch.tensor(p.data, requires_grad=True) for p in (hidden.W, hidden.b, output.W, output.b)
    ]
    logits = torch.tanh(torch.tensor(x.data) @ w.T + b) @ v.T + c
    reference = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    reference.backward()
    assert_close_torch(loss, reference)
    for param, expected in zip((hidden.W, hidden.b, output.W, output.b), (w, b, v, c), strict=True):
        assert_close_torch(param.grad, expected.grad)
    return model, x, y, loss_fn


@pytest.mark.parametrize("scale", [1.0, 1e-7])
def test_gradient_check_wrong_backward(scale):
    model, x, y, loss_fn = _small_gradient_mlp(1.0)

    def wrong_loss(pred, target):
        # Scaling the objective makes a 10% error small in absolute terms.
        loss = loss_fn(pred, target) * scale
        backward = loss._backward
        loss._backward = lambda grad: backward(1.1 * grad)
        return loss

    np.random.seed(42)
    assert gradient_check(model, x, y, wrong_loss) is False


def test_gradient_check_float32():
    backend.set_dtype("float32")
    model, x, y, loss_fn = _small_gradient_mlp(1.0)
    np.random.seed(42)
    assert gradient_check(model, x, y, loss_fn) is False


@pytest.mark.parametrize("offset", [np.nan, np.inf, -np.inf])
def test_gradient_check_nonfinite_loss(offset):
    model, x, y, loss_fn = _small_gradient_mlp(1.0)
    np.random.seed(42)
    assert gradient_check(model, x, y, lambda pred, target: loss_fn(pred, target) + offset) is False


@pytest.mark.parametrize("freeze", ["module", "weight", "layer"])
def test_gradient_check_freezing(monkeypatch, freeze):
    first, last = Dense(1), Dense(1)
    model = Sequential(first, last)
    x, y = Tensor([[1.0]]), Tensor([[0.0]])
    model(x)
    for param in model.parameters():
        param.data.fill(1)
    if freeze == "module":
        first.freeze()
    elif freeze == "weight":
        first.W.frozen = True
    else:
        first.frozen = True

    assert gradient_check(model, x, y, _loss)
    # Both weights affect the loss. Disconnect only one trainable weight.
    weight = first.W if freeze == "layer" else last.W
    monkeypatch.setattr(weight, "to_compute", lambda: Tensor(weight.data))
    assert not gradient_check(model, x, y, _loss)


def _weight_norm(model):
    # Train only the scale g of the first weight, with its direction frozen.
    model.freeze()
    weight = model.modules()[1].W
    WeightNorm(weight).g.frozen = False
    return model


@pytest.mark.parametrize("wrap,language_model", [
    pytest.param(partial(apply_lora, rank=2), True, id="lora"),
    pytest.param(apply_bitfit, True, id="bitfit"),
    pytest.param(partial(add_adapter, d_model=8, bottleneck=3), True, id="adapter"),
    pytest.param(partial(add_prompt, n_tokens=2, d_model=8), True, id="prompt"),
    pytest.param(_weight_norm, False, id="weight-norm"),
])
def test_gradient_check_covers_every_trained_weight(wrap, language_model):
    rng = np.random.default_rng(3)
    if language_model:
        model = GPT2(vocab_size=7, d_model=8, n_heads=2, n_layers=1, max_len=8, keep_prob=1.0)
        x = Tensor(rng.integers(1, 7, size=(2, 4)), dtype="int64")
    else:
        model = Sequential(Dense(3, activation="tanh"), Dense(2))
        x = Tensor(rng.normal(size=(3, 4)))
    model(x)
    model = wrap(model)
    named = [(name, p) for name, p in model.named_parameters() if not p.frozen]
    for _, p in named:
        # LoRA and adapters start with zero factors, which hide the gradient of the others.
        p.data[...] += rng.normal(0, 0.3, p.shape)
    projection = Tensor(rng.normal(size=model(x).shape))

    def check():
        return gradient_check(model, x, None, lambda out, _: (out * projection).sum(), num_checks=2)

    assert check()
    for name, p in named:
        if name.endswith(".bk"):
            continue  # One vector added to every key shifts all scores of a query, so its gradient is 0.
        copy = p._compute_copy
        # The same value with a gradient 1% too large.
        p._compute_copy = lambda copy=copy, p=p: copy() * 1.01 - Tensor(0.01 * p.data)
        assert not check(), name
        del p._compute_copy
    assert named and check()
