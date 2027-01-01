"""Trainer integration with deterministic batches and independent PyTorch CPU loops."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation import cutmix_batch, mixup_batch
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset, GeneratorDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.dropout import Dropout
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.nn.optim.schedulers import ExponentialDecay, Noam, ReduceLROnPlateau
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch

_LR = 0.125
_WEIGHT = np.array([[0.5, -0.25], [-0.125, 0.375], [0.25, 0.125]])
_BIAS = np.array([[0.125, 0.0, -0.25]])


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    # A rejected last step must not leak scaler state into another test.
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_scaling_factor(16)


@pytest.fixture
def gpu_amp(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    amp.STATE.scaler.step = 2


def _data(n=21):
    rng = np.random.default_rng(42)
    return rng.normal(size=(n, 2)), rng.integers(3, size=n, dtype=np.int64)


def _loader(data, batch_size=3):
    return DataLoader(ArrayDataset(*data), batch_size=batch_size, shuffle=False)


class _Classifier(Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x)


def _classifier(optimizer=SGD, model=Sequential):
    layer = Dense(3)
    layer.initialize((2,))
    layer.W.data[...] = _WEIGHT
    layer.b.data[...] = _BIAS
    trainer = Trainer(model(layer), optimizer(learning_rate=_LR), CrossEntropy(eps=0))
    return trainer, layer


def _metrics(logits, y):
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).double().mean().item()


def _reference(data, *, optimizer=torch.optim.SGD, epochs=1, accumulation=1,
               clip_norm=None, clip_value=None, validation=None):
    """Average each group of losses before backward, including the final short group."""
    w, b = (to_torch(a, requires_grad=True) for a in (_WEIGHT, _BIAS))
    opt = optimizer([w, b], lr=_LR)
    x, y = map(to_torch, data)
    batches = list(zip(x.split(3), y.split(3), strict=True))
    gradients, records = [], []
    for _ in range(epochs):
        metrics = []
        for start in range(0, len(batches), accumulation):
            group = batches[start:start + accumulation]
            if any(not inputs.isfinite().all() for inputs, _ in group):
                continue
            opt.zero_grad()
            for inputs, labels in group:
                logits = F.linear(inputs, w, b)
                loss = F.cross_entropy(logits, labels)
                metrics.append((loss.item(), (logits.argmax(1) == labels).double().mean().item()))
                (loss / len(group)).backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_([w, b], clip_norm)
            if clip_value is not None:
                torch.nn.utils.clip_grad_value_([w, b], clip_value)
            gradients.append((w.grad.clone(), b.grad.clone()))
            opt.step()
        loss, acc = np.mean(metrics, axis=0)
        val_loss, val_acc = None, None
        if validation is not None:
            vx, vy = map(to_torch, validation)
            val_loss, val_acc = _metrics(F.linear(vx, w, b), vy)
        records.append(dict(loss=loss, acc=acc, val_loss=val_loss, val_acc=val_acc))
    return w, b, gradients, records


def _check_steps(trainer, layer, loader, reference, *, epochs=1):
    w, b, gradients, _ = reference
    observed = []
    step = trainer.optimizer.step

    def record(params):
        observed.append((layer.W.grad.copy(), layer.b.grad.copy()))
        step(params)

    trainer.optimizer.step = record
    trainer.train(loader, epochs=epochs)
    assert len(observed) == len(gradients)
    for actual, expected in zip(observed, gradients, strict=True):
        for grad, ref in zip(actual, expected, strict=True):
            assert_close_torch(grad, ref, rtol=1e-10, atol=1e-12)
    assert_close_torch(layer.W.data, w, rtol=1e-10, atol=1e-12)
    assert_close_torch(layer.b.data, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("optimizer,torch_optimizer", [(SGD, torch.optim.SGD), (Adam, torch.optim.Adam)])
@pytest.mark.parametrize("accumulation", [1, 2, 3])
@pytest.mark.parametrize("clipping", [{}, {"clip_norm": 0.2}, {"clip_value": 0.1}],
                         ids=["plain", "norm", "value"])
def test_two_epochs(optimizer, torch_optimizer, accumulation, clipping):
    data = _data()
    trainer, layer = _classifier(optimizer)
    trainer.gradient_options.update(accumulation_steps=accumulation, **clipping)
    reference = _reference(data, optimizer=torch_optimizer, epochs=2, accumulation=accumulation, **clipping)
    _check_steps(trainer, layer, _loader(data), reference, epochs=2)


def test_forward_without_activation_kwargs():
    data = _data(6)
    trainer, layer = _classifier(model=_Classifier)
    _check_steps(trainer, layer, _loader(data), _reference(data))


@pytest.mark.parametrize("accumulation,steps", [(1, 12), (3, 2)])
def test_nan_discards_group_and_restarts(accumulation, steps):
    data = _data(45)
    # Corrupt batches 0, 7 and 10 of 15, with a clean group after the last rejection.
    data[0][[0, 21, 30], 0] = np.nan
    trainer, layer = _classifier()
    trainer.gradient_options["accumulation_steps"] = accumulation
    reference = _reference(data, accumulation=accumulation)
    assert len(reference[2]) == steps
    _check_steps(trainer, layer, _loader(data), reference)


def _linear(inputs, initial=1.0):
    # L = mean(X @ W.T) makes the gradient independent of W and exactly controllable.
    x = np.asarray(inputs, dtype=backend.DTYPE).reshape(len(inputs), -1)
    layer = Dense(1, bias=False)
    layer.initialize((x.shape[1],))
    layer.W.data.fill(initial)
    trainer = Trainer(Sequential(layer), SGD(learning_rate=_LR), lambda pred, y: pred.mean())
    return trainer, layer.W, _loader((x, np.zeros(len(x), dtype=np.int64)), batch_size=1)


def test_live_nan_policy():
    trainer, weight, loader = _linear([[np.nan, 3.0]])
    trainer.gradient_options["nan_inf_policy"] = "zero"
    trainer.train(loader)
    # Only the invalid coordinate is zeroed, the other still updates.
    assert_close_torch(weight.data, np.array([[1.0, 1.0 - _LR * 3]]))


def test_live_gradient_noise():
    trainer, weight, loader = _linear([2.0, 3.0])
    trainer.gradient_options.update(grad_noise_std=0.25, grad_noise_decay=0.5)
    np.random.seed(123)
    rng = np.random.RandomState(123)
    expected = 1.0 - _LR * (2.0 + rng.normal(0, 0.25) + 3.0 + rng.normal(0, 0.125))
    trainer.train(loader)
    assert weight.data.item() == pytest.approx(expected, abs=1e-12)


# Evaluation and epoch bookkeeping


def test_evaluate_weights_by_sample():
    trainer, _ = _classifier()
    x, y = _data(20)
    logits = F.linear(to_torch(x), to_torch(_WEIGHT), to_torch(_BIAS))
    # Make the small last batch entirely wrong, the others entirely correct.
    y[:] = logits.argmax(1).numpy()
    y[16:] = (y[16:] + 1) % 3
    expected = _metrics(logits, to_torch(y))
    assert trainer.evaluate(_loader((x, y), 8)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("training", [
    False, True,
])
@pytest.mark.parametrize("raises", [False, True])
def test_evaluate_restores_mode(training, raises):
    trainer, layer = _classifier()
    model = trainer.model
    if not training:
        model.eval()
    loader = _loader(_data(6))
    if raises:
        trainer.loss_fn = Mock(side_effect=RuntimeError("validation failed"))
        with pytest.raises(RuntimeError, match="validation failed"):
            trainer.evaluate(loader)
    else:
        trainer.evaluate(loader)
    assert model.training is layer.training is training
    assert backend.is_grad_enabled()


def test_evaluate_has_no_graph_or_updates():
    trainer, layer = _classifier()
    loss = trainer.loss_fn
    seen = []

    def observe(predictions, labels):
        assert not layer.training
        result = loss(predictions, labels)
        seen.extend([predictions, result])
        return result

    trainer.loss_fn = observe
    trainer.evaluate(_loader(_data(6)), enable_amp=False)
    assert len(seen) == 4
    for tensor in seen:
        assert not tensor.requires_grad
        assert not tensor._prev
    for param, initial in [(layer.W, _WEIGHT), (layer.b, _BIAS)]:
        assert param.grad is None
        assert_close_torch(param.data, initial, rtol=0, atol=0)


def test_dropout_after_validation():
    dropout = Dropout(keep_prob=0.5)
    dense = Dense(3)
    # Observe only the training and validation passes, excluding lazy initialization.
    dropout.initialize((8,))
    dense.initialize((8,))
    forward = dropout.forward
    outputs = []

    def observe(x):
        result = forward(x)
        outputs.append(result.data.copy())
        return result

    dropout.forward = observe
    trainer = Trainer(Sequential(dropout, dense), SGD(), CrossEntropy())
    loader = _loader((np.ones((8, 8)), np.arange(8) % 3), 8)
    trainer.train(loader, val_loader=loader, epochs=2)
    assert len(outputs) == 4
    for train, validation in zip(outputs[::2], outputs[1::2], strict=True):
        assert set(np.unique(train)) == {0.0, 2.0}
        np.testing.assert_array_equal(validation, np.ones((8, 8)))


def _check_history(trainer, records):
    assert trainer.trained_epochs == len(trainer.history.records) == len(records)
    for epoch, (actual, expected) in enumerate(zip(trainer.history.records, records, strict=True), 1):
        assert actual["epoch"] == epoch
        assert actual["lr"] == _LR
        assert actual["scale"] == 16
        assert np.isfinite(actual["time"]) and actual["time"] >= 0
        for key, value in expected.items():
            if value is None:
                assert actual[key] is None
            else:
                assert actual[key] == pytest.approx(value, abs=1e-12)


def test_history_and_absolute_epochs():
    data, validation = _data(11), _data(9)
    trainer, layer = _classifier()
    loader, val_loader = _loader(data), _loader(validation)
    w, b, _, records = _reference(data, epochs=2, validation=validation)
    trainer.train(loader, val_loader, epochs=1)
    _check_history(trainer, records[:1])
    before = layer.W.data.copy()
    trainer.train(loader, val_loader, epochs=1)
    _check_history(trainer, records[:1])
    np.testing.assert_array_equal(layer.W.data, before)
    trainer.train(loader, val_loader, epochs=2)
    _check_history(trainer, records)
    assert_close_torch(layer.W.data, w)
    assert_close_torch(layer.b.data, b)


def test_unsized_loader():
    data = _data(13)
    dataset = GeneratorDataset(lambda: zip(*data, strict=True))
    loader = DataLoader(dataset, batch_size=3, shuffle=False)
    trainer, layer = _classifier()
    trainer.gradient_options["accumulation_steps"] = 2
    reference = _reference(data, epochs=2, accumulation=2)
    _check_steps(trainer, layer, loader, reference, epochs=2)
    _check_history(trainer, reference[3])


def test_hook_order():
    trainer, _ = _classifier()
    events = []
    for name in ("on_epoch_start", "on_batch_start", "on_batch_end", "on_epoch_end"):
        def record(sender, *, event=name, epoch, batch=None, **kwargs):
            events.append((event, epoch, batch))

        trainer.register_hook(name, record)
    trainer.train(_loader(_data(6)), epochs=2)
    expected = []
    for epoch in range(2):
        expected.append(("on_epoch_start", epoch, None))
        for batch in range(2):
            expected.append(("on_batch_start", epoch, batch))
            expected.append(("on_batch_end", epoch, batch))
        expected.append(("on_epoch_end", epoch, None))
    assert events == expected


def test_unknown_hook():
    trainer, _ = _classifier()
    with pytest.raises(ValueError):
        trainer.register_hook("on_unknown", Mock())



# AMP step boundaries


def _amp_reference(inputs, accumulation):
    weight = torch.tensor([[1.0]], requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=_LR)
    scaler = torch.amp.GradScaler("cpu", init_scale=16, growth_interval=2)
    scales, weights, gradients = [], [], []
    for group in torch.tensor(inputs, dtype=torch.float32).split(accumulation):
        optimizer.zero_grad()
        for x in group:
            # Like Dense in autocast, multiply in half precision and reduce in float32.
            prediction = F.linear(x.reshape(1, 1).half(), weight.half())
            scaler.scale(prediction.float().mean()).backward()
        scaler.unscale_(optimizer)
        if weight.grad.isfinite().all():
            weight.grad.div_(len(group))
            torch.nn.utils.clip_grad_norm_([weight], 2.0)
            gradients.append(weight.grad.item())
        scaler.step(optimizer)
        scaler.update()
        scales.append(scaler.get_scale())
        weights.append(weight.item())
    return scales, weights, gradients


def _trace_amp(monkeypatch, trainer, weight):
    events, scales, weights, gradients = [], [], [], []

    def trace(owner, name):
        original = getattr(owner, name)

        def record(*args, **kwargs):
            if name == "step":
                gradients.append(weight.grad.item())
            result = original(*args, **kwargs)
            events.append(name)
            if name == "update_scale":
                scales.append(amp.STATE.scaler.scale)
                weights.append(weight.data.item())
            return result

        monkeypatch.setattr(owner, name, record)

    trace(Tensor, "backward")
    trace(amp, "unscale_grads")
    trace(trainer.grad_processor, "process")
    trace(trainer.optimizer, "step")
    trace(amp, "update_scale")
    return events, scales, weights, gradients


@pytest.mark.gpu
@pytest.mark.parametrize("accumulation", [1, 2])
def test_amp_step_order_and_growth(gpu_amp, monkeypatch, accumulation):
    inputs = [3, 3, 0.5, 1, -4, -2, 1.5]
    trainer, weight, loader = _linear(inputs)
    trainer.gradient_options.update(accumulation_steps=accumulation, clip_norm=2.0)
    events, scales, weights, gradients = _trace_amp(monkeypatch, trainer, weight)
    trainer.train(loader)
    expected_events = []
    for start in range(0, len(inputs), accumulation):
        expected_events.extend(["backward"] * len(inputs[start:start + accumulation]))
        expected_events.extend(["unscale_grads", "process", "step", "update_scale"])
    assert events == expected_events
    # S=16 and g=3: clipping before unscale would give 2/16.
    assert gradients[0] == pytest.approx(2, abs=1e-6)
    ref_scales, ref_weights, ref_gradients = _amp_reference(inputs, accumulation)
    assert scales == ref_scales
    assert gradients == pytest.approx(ref_gradients, abs=1e-6)
    assert weights == pytest.approx(ref_weights, abs=1e-6)
    assert trainer.history.records[0]["scale"] == scales[-1]
    assert weight.compute.dtype == np.float16


@pytest.mark.gpu
def test_last_rejection_ends_loss_scaling(gpu_amp):
    trainer, weight, loader = _linear([float("inf")])
    trainer.train(loader)
    with amp.autocast(enabled=False):
        loss = Tensor(3.0)
        assert amp.scale_loss(loss) is loss
    assert weight.data.item() == 1.0
    assert weight.grad is None or not weight.grad.any()
    assert amp.STATE.scaler.scale == 8


@pytest.mark.gpu
@pytest.mark.parametrize("invalid", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_amp_rejection_and_final_cleanup(gpu_amp, monkeypatch, invalid):
    # Reject a full group, resume with two good groups, then reject a short tail.
    inputs = [1, invalid, 0.5, 1.5, -1, 0.5, invalid]
    trainer, weight, loader = _linear(inputs)
    trainer.gradient_options["accumulation_steps"] = 2
    events, scales, weights, gradients = _trace_amp(monkeypatch, trainer, weight)
    trainer.train(loader)
    assert weight.grad is None or not weight.grad.any()
    assert trainer.grad_processor.accum_step == 0
    assert events.count("update_scale") == 4
    assert events.count("process") == events.count("step") == 2
    ref_scales, ref_weights, ref_gradients = _amp_reference(inputs, 2)
    assert scales == ref_scales
    assert weights == pytest.approx(ref_weights, abs=1e-6)
    assert gradients == pytest.approx(ref_gradients, abs=1e-6)
    assert weight.data.item() == pytest.approx(ref_weights[-1], abs=1e-6)
    assert trainer.history.records[0]["scale"] == scales[-1]


@pytest.mark.gpu
def test_train_amp_false_keeps_tiny_gradient(gpu_amp):
    trainer, weight, loader = _linear([1e-8], initial=0.0)
    trainer.train(loader, train_amp=False)
    assert weight.compute.dtype == weight.data.dtype == np.float32
    # A zero initial weight avoids rounding the update away even in float32.
    assert weight.data.item() == pytest.approx(-_LR * 1e-8, rel=1e-6, abs=0)


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", [
    False,
    True,
])
def test_validation_precision(gpu_amp, enabled):
    trainer, weight, loader = _linear([1.5])
    trainer.train(loader, val_loader=loader, eval_amp=enabled)
    assert weight.compute.dtype == (np.float16 if enabled else np.float32)


@pytest.mark.slow
@pytest.mark.parametrize("device,mixed", [
    pytest.param("cpu", False, id="cpu"),
    pytest.param("gpu", False, marks=pytest.mark.gpu, id="gpu"),
    pytest.param("gpu", True, marks=pytest.mark.gpu, id="gpu-amp"),
])
def test_overfit_one_batch(lunar, request, device, mixed):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
        lunar.set_mixed_precision(mixed)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 6)).astype(backend.DTYPE)
    y = np.arange(12) % 3
    loader = _loader((x, y), 12)
    model = Sequential(Dense(32, activation="relu"), Dense(3))
    trainer = Trainer(model, Adam(learning_rate=0.03), CrossEntropy())
    trainer.train(loader, epochs=60, train_amp=mixed)
    loss, acc = trainer.evaluate(loader, enable_amp=mixed)
    assert loss < 0.05
    assert acc == 1.0


@pytest.mark.gpu
def test_amp_history_uses_unscaled_loss(gpu_amp):
    trainer, _, loader = _linear([2.0])
    trainer.train(loader)
    assert trainer.history.records[0]["scale"] == 16
    assert trainer.history.records[0]["loss"] == 2.0


def test_evaluate_restores_mixed_modes():
    trainer, layer = _classifier()
    trainer.model.train()
    layer.eval()
    trainer.evaluate(_loader(_data(3)))
    assert trainer.model.training
    assert not layer.training


def test_train_reactivates_all_modules():
    trainer, _ = _classifier()
    trainer.model.eval()
    modes = []

    def observe(sender, **kwargs):
        modes.append([module.training for module in sender.model.modules()])

    trainer.register_hook("on_batch_start", observe)
    trainer.train(_loader(_data(3)))
    assert modes == [[True, True]]


def test_scheduler_indices():
    trainer, _ = _classifier()
    epoch = Mock(mode="epoch")
    batch = Mock(mode="batch")
    trainer.scheduler_manager.register(epoch)
    trainer.scheduler_manager.register(batch)
    trainer.train(_loader(_data(9)), epochs=2)
    assert [call.args for call in epoch.step.call_args_list] == [(0,), (1,)]
    assert [call.args for call in batch.step.call_args_list] == [(0,), (1,), (2,), (3,), (4,), (5,)]


# Interrupted epochs


class _Interrupt(BaseException):
    """Simulate Ctrl+C without interrupting pytest."""


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu_amp", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("source,accumulation", [
    ("loader", 1),
    ("loss", 1),
    ("hook", 1),
    ("accumulate", 1),
    ("loader", 2),
    ("loss", 2),
    ("hook", 2),
    ("accumulate", 2),
    ("policy", 1),
    ("policy", 2),
])
def test_interrupted_epoch(request, monkeypatch, device, source, accumulation):
    if device == "gpu_amp":
        request.getfixturevalue("gpu_amp")
    trainer, weight, loader = _linear([2.0, 6.0])
    trainer.gradient_options["accumulation_steps"] = accumulation
    error = _Interrupt() if source == "accumulate" else RuntimeError("interrupted")

    def broken_loader():
        yield next(iter(loader))
        raise error

    def second_loss(pred, y):
        if loss.call_count == 2:
            raise error
        return pred.mean()

    with monkeypatch.context() as patch:
        batches = loader
        if source == "loader":
            batches = broken_loader()
        elif source == "loss":
            loss = Mock(side_effect=second_loss)
            patch.setattr(trainer, "loss_fn", loss)
        elif source == "hook":
            patch.setitem(trainer.hooks, "on_batch_end", [Mock(side_effect=error)])
        elif source == "accumulate":
            patch.setattr(trainer.grad_processor, "accumulate", Mock(side_effect=error))
        elif source == "policy":
            # With accumulation=2, process() runs on the short final group.
            batches = [next(iter(loader))]
            patch.setitem(trainer.gradient_options, "nan_inf_policy", "ignore")

        if source == "policy":
            with pytest.raises(ValueError, match="nan_inf_policy.*ignore"):
                trainer.train(batches)
        else:
            with pytest.raises(type(error)) as caught:
                trainer.train(batches)
            assert caught.value is error

    assert weight.grad is None
    assert trainer.grad_processor.accum_step == 0
    assert amp.STATE.loss_scaled is False
    _check_history(trainer, [])
    # Only a completed step before the interruption can have changed W.
    stepped = accumulation == 1 and source in ("loader", "loss", "hook")
    before = 1.0 - _LR * 2 if stepped else 1.0
    assert weight.data.item() == before
    trainer.train(loader)
    # Separate SGD steps subtract lr * (2 + 6), a single group uses their mean.
    assert weight.data.item() == before - _LR * (8 if accumulation == 1 else 4)
    assert trainer.trained_epochs == 1


def test_exhausted_iterator():
    trainer, _, loader = _linear([2.0])
    with pytest.raises(ValueError):
        trainer.train(iter(list(loader)), epochs=2)
    _check_history(trainer, [{"loss": 2.0}])


def test_empty_epoch():
    trainer, _, _ = _linear([2.0])
    with pytest.raises(ValueError):
        trainer.train([])
    _check_history(trainer, [])


@pytest.mark.parametrize("validation", [False, True])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_callback_events(validation, accumulation):
    trainer, layer = _classifier()
    trainer.gradient_options["accumulation_steps"] = accumulation
    loader = _loader(_data(7))
    val = _loader(_data(4)) if validation else None
    events, metrics = [], []
    callback = Mock()

    def recorder(source, event):
        def record(sender, /, **logs):
            assert sender is trainer
            events.append((source, event, logs))
            if source == "hook" and event == "on_batch_start":
                x, y = logs["X"], logs["y"]
                logits = F.linear(to_torch(x.data), to_torch(layer.W.data), to_torch(layer.b.data))
                metrics.append(_metrics(logits, to_torch(y.data)))
            if event == "on_epoch_end":
                # Hooks use zero-based indices, History counts completed epochs.
                row = trainer.history.records[-1]
                assert row["epoch"] == logs["epoch"] + 1
                assert logs == dict(row, epoch=logs["epoch"])
                assert (logs["val_loss"] is not None) == validation
                assert (logs["val_acc"] is not None) == validation

        return record

    for name in ("on_train_start", "on_epoch_start", "on_batch_start",
                 "on_batch_end", "on_epoch_end", "on_train_end"):
        trainer.register_hook(name, recorder("hook", name))
        setattr(callback, name, recorder("callback", name))
    trainer.register_callbacks(callback)
    expected = []
    for first, target in [(0, 2), (2, 3)]:
        trainer.train(loader, val, epochs=target)
        expected.append(("on_train_start", {}))
        for epoch in range(first, target):
            expected.append(("on_epoch_start", dict(epoch=epoch)))
            for batch in range(3):
                indices = dict(epoch=epoch, batch=batch)
                expected.append(("on_batch_start", indices))
                loss, acc = metrics[3 * epoch + batch]
                expected.append(("on_batch_end", dict(**indices, loss=pytest.approx(loss), acc=pytest.approx(acc))))
            expected.append(("on_epoch_end", dict(epoch=epoch)))
        expected.append(("on_train_end", {}))

    assert len(events) == 2 * len(expected)
    for i, (name, fields) in enumerate(expected):
        hook, callback_event = events[2 * i:2 * i + 2]
        assert hook[:2] == ("hook", name)
        assert callback_event == ("callback", name, hook[2])
        for key, value in fields.items():
            assert hook[2][key] == value


@pytest.mark.parametrize("stop_at", ["on_batch_end", "on_epoch_end"])
def test_callback_stop_training(stop_at):
    trainer, _ = _classifier()
    loader = _loader(_data(6))
    events = []

    class Stop:
        def on_train_start(self, sender, **logs):
            assert sender.stop_training is False

        def on_epoch_start(self, sender, **logs):
            pass

        def on_batch_start(self, sender, **logs):
            pass

        def on_batch_end(self, sender, **logs):
            events.append((logs["epoch"], logs["batch"]))
            if stop_at == "on_batch_end" and events[-1] == (2, 0):
                sender.stop_training = True

        def on_epoch_end(self, sender, **logs):
            events.append((logs["epoch"], "end"))
            if stop_at == "on_epoch_end" and logs["epoch"] == 2:
                sender.stop_training = True

        def on_train_end(self, sender, **logs):
            events.append("done")

    trainer.register_callbacks([Stop()])
    for target in (3, 5):
        events.clear()
        start = trainer.trained_epochs
        trainer.train(loader, epochs=5)
        assert trainer.trained_epochs == len(trainer.history.records) == target
        assert events == [(i, j) for i in range(start, target) for j in (0, 1, "end")] + ["done"]


# K-646: host reads per step. A read of a GPU array makes the host wait for the GPU.


class _HostReads(np.ndarray):
    """NumPy array that counts how often its values are turned into Python objects."""

    count = 0

    def __array_wrap__(self, array, context=None, return_scalar=False):
        # Keep 0-d results as arrays, like CuPy does, so that reading them is counted too.
        return np.asarray(array).view(_HostReads)

    def __array_function__(self, func, types, args, kwargs):
        result = super().__array_function__(func, types, args, kwargs)
        return result.view(_HostReads) if isinstance(result, np.ndarray) else result

    def _read(self):
        _HostReads.count += 1
        return self.view(np.ndarray)

    def __bool__(self):
        return bool(self._read())

    def __float__(self):
        return float(self._read())

    def item(self, *args):
        return self._read().item(*args)

    def tolist(self):
        return self._read().tolist()


def _host_reads_per_step(monkeypatch, layers, mixed, options):
    """Count the host reads of the second of three steps of an MLP with `layers` Dense layers."""
    model = Sequential(*[Dense(4) for _ in range(layers - 1)], Dense(3))
    trainer = Trainer(model, SGD(learning_rate=0.01), CrossEntropy())
    trainer.gradient_options.update(options)
    counts = []

    if backend.is_gpu():
        import cupy

        # bool(), float(), item() and tolist() of a CuPy array all go through get().
        get, reads = cupy.ndarray.get, []

        def counting_get(array, *args, **kwargs):
            reads.append(array.shape)
            return get(array, *args, **kwargs)

        monkeypatch.setattr(cupy.ndarray, "get", counting_get)
        trainer.register_hook("on_batch_start", lambda trainer, **logs: counts.append(len(reads)))
    else:
        process = trainer.grad_processor.process

        def process_counted(modules):
            for p in modules.parameters():
                p.grad = p.grad.view(_HostReads)
            return process(modules)

        monkeypatch.setattr(trainer.grad_processor, "process", process_counted)
        monkeypatch.setattr(_HostReads, "count", 0)
        trainer.register_hook("on_batch_start", lambda trainer, **logs: counts.append(_HostReads.count))

    x, y = _data(9)
    trainer.train(_loader((x.astype(backend.DTYPE), y)), train_amp=mixed)
    assert trainer.trained_steps == 3
    if mixed:
        assert all(p.compute.dtype == np.float16 for p in model.parameters())
    return counts[2] - counts[1]


@pytest.mark.parametrize("options", [{}, {"clip_norm": 1e-3}, {"clip_norm_per_layer": 1e-3}],
                         ids=["default", "clip-norm", "clip-per-parameter"])
@pytest.mark.parametrize("device,mixed", [
    pytest.param("cpu", False, id="cpu"),
    pytest.param("gpu", False, marks=pytest.mark.gpu, id="gpu"),
    pytest.param("gpu", True, marks=pytest.mark.gpu, id="gpu-amp"),
])
def test_host_reads_do_not_grow_with_parameters(request, lunar, monkeypatch, device, mixed, options):
    if device == "gpu":
        request.getfixturevalue("gpu_amp")
        lunar.set_mixed_precision(mixed)
    few = _host_reads_per_step(monkeypatch, 2, mixed, options)
    many = _host_reads_per_step(monkeypatch, 20, mixed, options)
    # At least the finiteness check and the norm statistics need one read each.
    assert few >= 2
    assert many == few


@pytest.mark.parametrize("mix", [mixup_batch, cutmix_batch])
@pytest.mark.parametrize("device,mixed", [
    pytest.param("cpu", False, id="cpu"),
    pytest.param("gpu", False, marks=pytest.mark.gpu, id="gpu"),
    pytest.param("gpu", True, marks=pytest.mark.gpu, id="gpu-amp"),
])
def test_step_on_a_mixed_batch(request, lunar, device, mixed, mix):
    """The soft labels of mixup and cutmix train through CrossEntropy, as in PyTorch."""
    if device == "gpu":
        request.getfixturevalue("gpu_amp")
        lunar.set_mixed_precision(mixed)
    rng = np.random.default_rng(8)
    images = backend.xp.asarray(rng.random((8, 1, 4, 4)), dtype=backend.DTYPE)
    classes = backend.xp.asarray([0, 1, 2, 0, 1, 2, 0, 1])
    x, y = mix(images, classes, alpha=1.0, num_classes=3)
    x = x.reshape(8, -1)
    mixed_labels = backend.to_device(y, "cpu")
    assert np.any((mixed_labels > 0) & (mixed_labels < 1))

    weight, bias = rng.normal(size=(3, 16)), rng.normal(size=(1, 3))
    layer = Dense(3)
    layer.initialize((16,))
    for param, values in ((layer.W, weight), (layer.b, bias)):
        param.data[...] = backend.xp.asarray(values)
    trainer = Trainer(Sequential(layer), SGD(learning_rate=_LR), CrossEntropy(eps=0))
    trainer.train([(Tensor(x), Tensor(y))], epochs=1, train_amp=mixed)

    w, b = (to_torch(a.astype(backend.DTYPE), requires_grad=True) for a in (weight, bias))
    labels = to_torch(mixed_labels)
    logits = F.linear(to_torch(x), w, b)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    tolerance = dict(rtol=5e-3, atol=2e-3) if mixed else {}
    for param, ref, start in ((layer.W, w, weight), (layer.b, b, bias)):
        expected = (ref - _LR * ref.grad).detach()
        assert_close_torch(param.data, expected, **tolerance)
        assert np.abs(expected.numpy() - start).max() > 1e-2
    # The accuracy counts a prediction as correct if it is the class with the largest share.
    record = trainer.history.records[0]
    assert record["loss"] == pytest.approx(loss.item(), rel=5e-3 if mixed else 1e-5)
    assert record["acc"] == pytest.approx((logits.argmax(1) == labels.argmax(1)).double().mean().item())


def test_history_snapshots_learning_rate():
    trainer, _ = _classifier()
    trainer.optimizer.learning_rate[...] = 0.1

    def halve_rate(sender, **kwargs):
        sender.optimizer.learning_rate *= 0.5

    trainer.register_hook("on_epoch_end", halve_rate)
    trainer.train(_loader(_data(3)), epochs=3)
    rates = [row["lr"] for row in trainer.history.records]
    np.testing.assert_array_equal(rates, [0.1 * 0.5**epoch for epoch in range(3)])


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("cls,options,expected", [
    pytest.param(ExponentialDecay, {"decay_rate": 0.8}, [0.2 * 0.8**e for e in range(4)], id="epoch"),
    # Two updates per epoch. The record holds the rate of the second one, t = 2e + 2.
    pytest.param(Noam, {"model_dim": 16, "warmup_steps": 4},
                 [0.25 * min(t / 8, t**-0.5) for t in (2, 4, 6, 8)], id="step"),
    # No loss improves by 1e9, so every epoch after the first ends with a cut, already in its record.
    pytest.param(ReduceLROnPlateau, {"factor": 0.5, "patience": 0, "threshold": 1e9},
                 [0.2, 0.1, 0.05, 0.025], id="metric"),
])
def test_history_follows_the_scheduler(cls, options, expected, resume):
    def scheduled():
        trainer, _ = _classifier()
        trainer.optimizer.learning_rate[...] = 0.2
        trainer.optimizer.scheduler = cls(trainer.optimizer, "learning_rate", **options)
        return trainer

    trainer, loader = scheduled(), _loader(_data(6))
    if resume:
        trainer.train(loader, epochs=2)
        state = trainer.state_dict()
        trainer = scheduled()
        trainer.load_state_dict(state)
    trainer.train(loader, epochs=4)
    rates = [float(row["lr"]) for row in trainer.history.records]
    np.testing.assert_allclose(rates, expected, rtol=1e-12)
