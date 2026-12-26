"""EMA oracles for optimizer steps, validation, sampling and resumption."""

import numpy as np
import pytest
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm, Dense
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.train.callbacks import Callback, ModelCheckpoint, ModelEMA
from tests.helpers import assert_close_torch, to_torch
from tests.train.test_trainer import _LR, _classifier, _data, _linear, _loader


@pytest.fixture(autouse=True)
def _setup(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


@pytest.mark.parametrize("decay", [-0.01, 1, 1.1, np.nan])
def test_decay(decay):
    with pytest.raises(ValueError, match="decay"):
        ModelEMA(decay)


def test_lazy():
    model = Sequential(Dense(2))
    ema = ModelEMA()
    assert isinstance(ema, Callback)
    with pytest.raises(RuntimeError, match="forward"):
        ema.update(model)
    with pytest.raises(RuntimeError, match="forward"), ema.average_weights(model):
        pytest.fail("A lazy model cannot be sampled")


@pytest.mark.parametrize("optimizer,reference", [(SGD, torch.optim.SGD), (Adam, torch.optim.Adam)])
def test_thirty_steps(optimizer, reference):
    trainer, layer = _classifier(optimizer)
    net = torch.nn.Linear(2, 3).double()
    net.weight.data.copy_(to_torch(layer.W.data))
    net.bias.data.copy_(to_torch(layer.b.data).flatten())
    opt = reference(net.parameters(), lr=_LR)
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.82))
    data = _data(90)
    x, y = map(to_torch, data)
    for inputs, labels in zip(x.split(3), y.split(3), strict=True):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(inputs), labels).backward()
        opt.step()
        avg.update_parameters(net)

    ema = ModelEMA(0.82)
    trainer.register_callbacks(ema)
    trainer.train(_loader(data))
    assert trainer.trained_steps == 30
    ema.copy_to(trainer.model)
    assert_close_torch(layer.W.data, avg.module.weight, atol=1e-12, rtol=1e-10)
    assert_close_torch(layer.b.data[0], avg.module.bias, atol=1e-12, rtol=1e-10)


def test_batchnorm_buffers():
    bn = BatchNorm(1)
    net = torch.nn.BatchNorm1d(2).double()
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.75), use_buffers=False)
    ema = ModelEMA(0.75)
    for scale in (1, 3, 5):
        x = scale * np.arange(8, dtype=float).reshape(4, 2)
        bn(Tensor(x))
        net(to_torch(x))
        bn.W.data.fill(scale)
        net.weight.data.fill_(scale)
        avg.update_parameters(net)
        ema.update(bn)
    bn.running_mean.fill(-1)
    bn.running_var.fill(-2)
    with ema.average_weights(bn):
        assert_close_torch(bn.W.data[0], avg.module.weight)
        assert_close_torch(bn.running_mean[0], avg.module.running_mean)
        assert_close_torch(bn.running_var[0], avg.module.running_var)
    np.testing.assert_array_equal(bn.running_mean, -1)
    np.testing.assert_array_equal(bn.running_var, -2)
    ema.copy_to(bn)
    assert_close_torch(bn.running_mean[0], avg.module.running_mean)


def test_shared_frozen_weight():
    a, b = Dense(2), Dense(2)
    model = Sequential(a, b)
    model(Tensor(np.eye(2)))
    b.W = a.W
    a.W.frozen = True
    ema = ModelEMA(0.75)
    a.W.data.fill(2)
    ema.update(model)
    a.W.data.fill(6)
    with ema.average_weights(model):
        np.testing.assert_array_equal(b.W.data, 2)
    ema.update(model)
    ema.copy_to(model)
    np.testing.assert_array_equal(a.W.data, 3)
    assert b.W is a.W and a.W.frozen


@pytest.mark.parametrize("validation", [False, True])
def test_accumulation(validation):
    trainer, weight, batches = _linear([1, 1, 1, 2, 2, 2, 4])
    trainer.gradient_options["accumulation_steps"] = 3
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    trainer.train(batches, batches if validation else None)
    assert trainer.trained_steps == 3
    expected = 0.75 * (0.75 * (1 - _LR) + 0.25 * (1 - 3 * _LR)) + 0.25 * (1 - 7 * _LR)
    if validation:
        assert trainer.history.records[0]["val_loss"] == pytest.approx(expected * 13 / 7)
    ema.copy_to(trainer.model)
    assert weight.data.item() == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_validation_and_checkpoint(enabled, tmp_path):
    trainer, layer = _classifier()
    batches = _loader(_data(6))
    ema = ModelEMA(0.75, use_for_eval=enabled)
    path = tmp_path / "best.npz"
    snapshots = []

    class Legacy:
        def on_batch_end(self, trainer, **logs):
            snapshots.append(layer.W.data.copy())

        def noop(self, trainer, **logs):
            pass

        on_train_start = on_epoch_start = on_batch_start = on_epoch_end = on_train_end = noop

    trainer.register_callbacks([Legacy(), ema, ModelCheckpoint(path)])
    trainer.train(batches, batches)
    np.testing.assert_array_equal(layer.W.data, snapshots[-1])
    other, restored = _classifier()
    ModelCheckpoint.load(path, other.model)
    np.testing.assert_array_equal(restored.W.data, snapshots[-1])
    with ema.average_weights(trainer.model):
        np.testing.assert_allclose(layer.W.data, 0.75 * snapshots[0] + 0.25 * snapshots[1])
        averaged = trainer.evaluate(batches)[0]
    normal = trainer.evaluate(batches)[0]
    assert abs(normal - averaged) > 1e-5
    assert trainer.history.records[0]["val_loss"] == pytest.approx(averaged if enabled else normal)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupted_validation(error):
    trainer, weight, batches = _linear([1, 2])
    trainer.register_callbacks(ModelEMA(0.75))
    events = []
    trainer.register_hook("on_validation_start", lambda t, epoch: events.append(("start", epoch)))
    trainer.register_hook("on_validation_end", lambda t, epoch: events.append(("end", epoch)))

    def interrupted():
        assert weight.data.item() == 1 - 1.5 * _LR
        raise error("interrupted")
        yield

    with pytest.raises(error, match="interrupted"):
        trainer.train(batches, interrupted())
    assert events == [("start", 0), ("end", 0)]
    assert weight.data.item() == 1 - 3 * _LR


def test_resume(tmp_path):
    trainer, _ = _classifier(Adam)
    batches = _loader(_data(12))
    ema = ModelEMA(0.8, use_for_eval=False)
    trainer.register_callbacks(ema)
    trainer.train(batches)
    lunarlearn.save(trainer, tmp_path / "trainer")
    lunarlearn.save(ema, tmp_path / "ema")
    other, _ = _classifier(Adam)
    restored = ModelEMA()
    other.load_state_dict(lunarlearn.load(tmp_path / "trainer"))
    restored.load_state_dict(lunarlearn.load(tmp_path / "ema"))
    assert not restored.use_for_eval
    other.register_callbacks(restored)
    for run, callback in [(trainer, ema), (other, restored)]:
        run.train(batches, epochs=3)
        callback.copy_to(run.model)
    for a, b in zip(trainer.model.parameters(), other.model.parameters(), strict=True):
        np.testing.assert_array_equal(a.data, b.data)


@pytest.mark.gpu
def test_amp_rejection(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(16)
    trainer, weight, batches = _linear([1, 2, float("inf")])
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    trainer.train(batches)
    assert trainer.trained_steps == 2
    assert amp.STATE.scaler.scale == 8
    ema.copy_to(trainer.model)
    assert weight.data.dtype == gpu.float32
    assert weight.data.item() == 1 - 1.5 * _LR


@pytest.mark.gpu
def test_move(lunar, gpu):
    lunar.set_dtype("float32")
    trainer, weight, _ = _linear([1])
    ema = ModelEMA(0.75)
    ema.update(trainer.model)
    trainer.model.to("gpu")
    weight.data.fill(5)
    ema.update(trainer.model)
    with ema.average_weights(trainer.model):
        assert isinstance(weight.data, gpu.ndarray)
        assert weight.data.item() == 2
    assert weight.data.item() == 5
    trainer.model.to("cpu")
    ema.copy_to(trainer.model)
    np.testing.assert_array_equal(weight.data, 2)
