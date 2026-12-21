"""Callback contracts at epoch boundaries and numerical checks of master weights."""

import numpy as np
import pytest

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor import ops
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Conv2D, Dense, Dropout
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train import callbacks
from lunarlearn.train.callbacks import EarlyStopping, ModelCheckpoint, gradient_check
from lunarlearn.train.trainer import Trainer
from tests.helpers import numeric_grad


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


@pytest.mark.xfail(strict=True, reason="K-286")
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


@pytest.mark.xfail(strict=True, reason="K-286")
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


@pytest.mark.xfail(strict=True, reason="K-286")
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


@pytest.mark.xfail(strict=True, reason="K-286")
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
@pytest.mark.xfail(strict=True, reason="K-286")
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
@pytest.mark.xfail(strict=True, reason="K-286")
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


@pytest.mark.xfail(strict=True, reason="K-589")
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
