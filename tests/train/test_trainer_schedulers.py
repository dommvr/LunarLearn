"""Compare the timing and effects of Trainer schedules with PyTorch CPU."""

from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim import lr_scheduler as ref

import lunarlearn
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.droppath import DropPath
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim import schedulers as s
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.callbacks import Callback, ModelCheckpoint
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch
from tests.train.test_trainer import _BIAS, _LR, _WEIGHT, _classifier, _data, _loader

pytestmark = pytest.mark.usefixtures("lunar")


def _reference(groups=None):
    w, b = (to_torch(a, requires_grad=True) for a in (_WEIGHT, _BIAS))
    opt = torch.optim.SGD(groups(w, b) if groups else [w, b], lr=_LR)
    return w, b, opt


def _update(w, b, opt, batches):
    opt.zero_grad()
    losses = [F.cross_entropy(F.linear(x, w, b), y) for x, y in batches]
    torch.stack(losses).mean().backward()
    opt.step()
    return [loss.item() for loss in losses]


def _check(layer, w, b):
    assert_close_torch(layer.W.data, w)
    assert_close_torch(layer.b.data, b)


# K-384 hides K-385 for step schedulers. Legacy batch exposes K-385 directly.
@pytest.mark.parametrize("kind", [
    pytest.param("cycle"),
    pytest.param("noam"),
    pytest.param("batch"),
])
def test_global_steps(kind):
    trainer, layer = _classifier()
    trainer.gradient_options["accumulation_steps"] = 2
    data = _data(15)
    x, y = map(to_torch, data)
    batches = list(zip(x.split(3), y.split(3), strict=True))
    w, b, opt = _reference()
    if kind == "cycle":
        schedule = s.OneCycleLR(trainer.optimizer, "learning_rate", max_value=0.25, total_steps=9)
        oracle = ref.OneCycleLR(opt, max_lr=0.25, total_steps=9, cycle_momentum=False)
    else:
        schedule = s.Noam(trainer.optimizer, "learning_rate", model_dim=16, warmup_steps=4)
        if kind == "batch":
            schedule.mode = "batch"
        oracle = ref.LambdaLR(opt, lambda i: min((i + 1) / 8, (i + 1) ** -0.5) / (4 * _LR))
    schedule.step = Mock(wraps=schedule.step)
    trainer.scheduler_manager.register(schedule)
    for end in (1, 3):
        for _ in range(trainer.trained_epochs, end):
            for start in range(0, 5, 2):
                _update(w, b, opt, batches[start:start + 2])
                oracle.step()
        trainer.train(_loader(data), epochs=end, train_amp=False)
        assert [c.args[0] for c in schedule.step.call_args_list] == list(range(3 * end))
        _check(layer, w, b)


@pytest.mark.parametrize("mode", [
    pytest.param("step"),
    pytest.param("batch"),
])
def test_rejected_group_reuses_index(mode):
    trainer, layer = _classifier()
    trainer.gradient_options["accumulation_steps"] = 2
    schedule = s.Noam(trainer.optimizer, "learning_rate", model_dim=16, warmup_steps=4)
    schedule.mode = mode
    schedule.step = Mock(wraps=schedule.step)
    trainer.scheduler_manager.register(schedule)
    data = _data(15)
    data[0][9, 0] = np.nan
    trainer.train(_loader(data), train_amp=False)
    assert [c.args[0] for c in schedule.step.call_args_list] == [0, 1, 1]
    w, b, opt = _reference()
    oracle = ref.LambdaLR(opt, lambda i: (i + 1) / (32 * _LR))
    x, y = map(to_torch, data)
    batches = list(zip(x.split(3), y.split(3), strict=True))
    for group in (batches[:2], batches[4:]):
        _update(w, b, opt, group)
        oracle.step()
    _check(layer, w, b)


@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter", "path"])
def test_epoch_targets(owner, monkeypatch):
    trainer, layer = _classifier()
    path = DropPath(keep_prob=1.)
    target = dict(optimizer=trainer.optimizer, layer=layer, parameter=layer.W, path=path)[owner]
    attr = dict(optimizer="learning_rate", path="keep_prob").get(owner, "lr_scale")
    target.scheduler = s.LinearWarmup(target, attr, warmup_epochs=3, total_epochs=6)
    target.scheduler.step = Mock(wraps=target.scheduler.step)
    model = Sequential(path, layer) if owner == "path" else Sequential(layer)
    trainer = Trainer(model, trainer.optimizer, trainer.loss_fn)
    draws = np.array([[0.1], [0.45], [0.8]])
    if owner == "path":
        monkeypatch.setattr(np.random, "rand", lambda *shape: draws.reshape(shape))
    data = _data(3)
    x, y = map(to_torch, data)
    w, b, opt = _reference(lambda w, b: [{"params": [w]}, {"params": [b]}])
    for i in range(3):
        factor = (i + 1) / 3
        opt.param_groups[0]["lr"] = _LR * (factor if owner != "path" else 1)
        opt.param_groups[1]["lr"] = _LR * (factor if owner in ("optimizer", "layer") else 1)
        inputs = x * to_torch((draws < factor) / factor) if owner == "path" else x
        _update(w, b, opt, [(inputs, y)])
        trainer.train(_loader(data), epochs=i + 1, train_amp=False)
        assert float(getattr(target, attr)) == pytest.approx(factor * (_LR if owner == "optimizer" else 1))
        assert not np.array_equal(layer.W.data, _WEIGHT)
        _check(layer, w, b)
    assert [c.args[0] for c in target.scheduler.step.call_args_list] == [0, 1, 2]


@pytest.mark.parametrize("validation", [True, False])
@pytest.mark.parametrize("cls", [s.ReduceLROnPlateau, s.AdaS])
def test_end_of_epoch_metric(cls, validation):
    trainer, layer = _classifier()
    if cls is s.AdaS:
        # With no upward adjustment, one miss matches torch patience=0.
        schedule = cls(trainer.optimizer, "learning_rate", patience=1, factor_up=1., max_value=1.)
    else:
        schedule = cls(trainer.optimizer, "learning_rate", patience=0, factor=0.5, threshold=0.)
    schedule.step = Mock(wraps=schedule.step)
    trainer.scheduler_manager.register(schedule)
    data = np.ones((6, 2)), np.zeros(6, dtype=np.int64)
    val = np.ones((4, 2)), np.ones(4, dtype=np.int64)
    x, y = map(to_torch, data)
    vx, vy = map(to_torch, val)
    w, b, opt = _reference()
    oracle = ref.ReduceLROnPlateau(opt, patience=0, factor=0.5, threshold=0.)
    metrics, rates = [], []
    for _ in range(4):
        losses = [_update(w, b, opt, [(a, t)])[0] for a, t in zip(x.split(3), y.split(3), strict=True)]
        metric = F.cross_entropy(F.linear(vx, w, b), vy).item() if validation else np.mean(losses)
        metrics.append(metric)
        oracle.step(metric)
        rates.append(opt.param_groups[0]["lr"])
    actual = []
    trainer.register_hook("on_epoch_end", lambda trainer, **kw: actual.append(float(trainer.optimizer.learning_rate)))
    trainer.train(_loader(data), _loader(val) if validation else None, epochs=4, train_amp=False, eval_amp=False)
    assert [c.args[0] for c in schedule.step.call_args_list] == pytest.approx(metrics)
    assert actual == pytest.approx(rates)
    _check(layer, w, b)


def _epoch_rates(trainer):
    rates = []

    def record(trainer, batch, **kwargs):
        if batch == 0:
            rates.append(float(trainer.optimizer.learning_rate))

    trainer.register_hook("on_batch_start", record)
    return rates


@pytest.mark.parametrize("ends", [(5,), (1, 5), (3, 5)])
@pytest.mark.parametrize("validation", [True, False])
@pytest.mark.parametrize("multiplier", [1, 3])
@pytest.mark.parametrize("cls", [s.ReduceLROnPlateau, s.AdaS])
def test_gradual_epoch_rates(cls, multiplier, validation, ends):
    trainer, layer = _classifier()
    if cls is s.AdaS:
        after = cls(trainer.optimizer, "learning_rate", patience=1, factor_up=1., max_value=1.)
    else:
        after = cls(trainer.optimizer, "learning_rate", patience=0, factor=0.5, threshold=0.)
    after.step = Mock(wraps=after.step)
    schedule = s.GradualWarmup(trainer.optimizer, "learning_rate", 2, multiplier, after)
    trainer.scheduler_manager.register(schedule)
    actual = _epoch_rates(trainer)
    data = np.ones((6, 2)), np.zeros(6, dtype=np.int64)
    val = np.ones((4, 2)), np.ones(4, dtype=np.int64)
    x, y = map(to_torch, data)
    vx, vy = map(to_torch, val)
    w, b, opt = _reference()
    expected, metrics = [], []
    for epoch in range(5):
        if epoch == 0:
            opt.param_groups[0]["lr"] = _LR * (0.5 if multiplier == 1 else 2.)
        elif epoch == 1:
            opt.param_groups[0]["lr"] = _LR * multiplier
            oracle = ref.ReduceLROnPlateau(opt, patience=0, factor=0.5, threshold=0.)
        expected.append(opt.param_groups[0]["lr"])
        losses = [_update(w, b, opt, [(a, t)])[0] for a, t in zip(x.split(3), y.split(3), strict=True)]
        if epoch >= 1:
            metric = F.cross_entropy(F.linear(vx, w, b), vy).item() if validation else np.mean(losses)
            metrics.append(metric)
            oracle.step(metric)
    for end in ends:
        trainer.train(_loader(data), _loader(val) if validation else None, epochs=end, train_amp=False, eval_amp=False)
    assert actual == pytest.approx(expected)
    assert [c.args[0] for c in after.step.call_args_list] == pytest.approx(metrics)
    _check(layer, w, b)


@pytest.mark.parametrize("patience", [0, 1])
def test_plateau_skipped_first_batch(patience):
    trainer, layer = _classifier()
    trainer.gradient_options["nan_inf_policy"] = "skip"
    schedule = s.ReduceLROnPlateau(trainer.optimizer, "learning_rate", patience=patience, factor=0.5)
    trainer.scheduler_manager.register(schedule)
    actual = _epoch_rates(trainer)
    bad = _data(3)
    bad[0][0, 0] = np.nan
    trainer.train(_loader(bad), epochs=1, train_amp=False)
    assert trainer.trained_steps == 0
    data = _data(3)
    trainer.train(_loader(data), epochs=6, train_amp=False)
    w, b, opt = _reference()
    oracle = ref.ReduceLROnPlateau(opt, patience=patience, factor=0.5, threshold_mode="abs")
    expected = [_LR]
    oracle.step(np.nan)
    for _ in range(5):
        expected.append(opt.param_groups[0]["lr"])
        oracle.step(_update(w, b, opt, [tuple(map(to_torch, data))])[0])
    assert actual == pytest.approx(expected)
    _check(layer, w, b)


# Schedulers assigned or replaced after the Trainer was created (K-657).

def _owned(owner):
    """Return a Trainer without schedules, its layer and the owner of a rate attribute."""
    trainer, layer = _classifier()
    target = dict(optimizer=trainer.optimizer, layer=layer, parameter=layer.W)[owner]
    return trainer, layer, target, "learning_rate" if owner == "optimizer" else "lr_scale"


def _recorded_rates(trainer, target, attr):
    rates = []

    def record(trainer, batch, **kwargs):
        if batch == 0:
            rates.append(float(getattr(target, attr)))

    trainer.register_hook("on_batch_start", record)
    return rates


def _warmup(target, attr):
    schedule = s.LinearWarmup(target, attr, warmup_epochs=4, total_epochs=8)
    schedule.step = Mock(wraps=schedule.step)
    return schedule


def _epochs(schedule):
    return [call.args[0] for call in schedule.step.call_args_list]


@pytest.mark.parametrize("ends", [(4,), (1, 2, 4)])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
def test_scheduler_assigned_after_trainer(owner, ends):
    results = []
    for late in (False, True):
        trainer, layer, target, attr = _owned(owner)
        base = getattr(target, attr)
        target.scheduler = _warmup(target, attr)
        if not late:
            trainer = Trainer(trainer.model, trainer.optimizer, trainer.loss_fn)
        rates = _recorded_rates(trainer, target, attr)
        for end in ends:
            trainer.train(_loader(_data(6)), epochs=end, train_amp=False)
        assert rates == pytest.approx([base * i / 4 for i in (1, 2, 3, 4)])
        assert _epochs(target.scheduler) == [0, 1, 2, 3]
        results.append((layer.W.data.copy(), layer.b.data.copy()))
    for early, late in zip(*results, strict=True):
        np.testing.assert_array_equal(late, early)


@pytest.mark.parametrize("replacement", ["schedule", None])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
def test_replaced_scheduler_stops(owner, replacement):
    trainer, _, target, attr = _owned(owner)
    initial = getattr(target, attr)
    base = float(initial)
    old = target.scheduler = _warmup(target, attr)
    trainer = Trainer(trainer.model, trainer.optimizer, trainer.loss_fn)
    rates = _recorded_rates(trainer, target, attr)
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    new = None
    if replacement is not None:
        setattr(target, attr, initial)
        new = _warmup(target, attr)
    target.scheduler = new
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert _epochs(old) == [0, 1]
    if new is None:
        assert rates == pytest.approx([base / 4, base / 2, base / 2, base / 2])
    else:
        assert _epochs(new) == [2, 3]
        assert rates == pytest.approx([base / 4, base / 2, base * 3 / 4, base])
    assert old not in trainer.scheduler_manager.schedulers


@pytest.mark.parametrize("owned", [False, True])
def test_manual_registration_survives(owned):
    trainer, layer, target, attr = _owned("layer")
    manual = _warmup(target, attr)
    trainer.scheduler_manager.register(manual)
    if owned:
        # Registering by hand was the only way to add a late scheduler. It still steps once.
        layer.scheduler = manual
    trainer.optimizer.scheduler = _warmup(trainer.optimizer, "learning_rate")
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    layer.scheduler = trainer.optimizer.scheduler = None
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert _epochs(manual) == [0, 1, 2, 3]


@pytest.mark.parametrize("replaced", [False, True])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
def test_resume_with_late_scheduler(tmp_path, owner, replaced):
    def build():
        trainer, layer, target, attr = _owned(owner)
        if replaced:
            target.scheduler = s.LinearWarmup(target, attr, warmup_epochs=2, total_epochs=3)
            trainer = Trainer(trainer.model, trainer.optimizer, trainer.loss_fn)
            trainer.scheduler_manager.step(epoch=0)
        target.scheduler = s.CosineAnnealing(target, attr, max_epochs=5)
        return trainer, layer, _recorded_rates(trainer, target, attr)

    # Saving before the first train() call must not see the replaced scheduler either.
    path = tmp_path / "late.npz"
    trainer, layer, rates = build()
    lunarlearn.save(trainer, path)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    # Cosine annealing: base * (1 + cos(pi * epoch / 5)) / 2.
    factors = (1 + np.cos(np.pi * np.arange(4) / 5)) / 2
    base = rates[0]
    assert rates == pytest.approx(base * factors)
    for start in (0, 2):
        if start:
            source, _, _ = build()
            source.train(_loader(_data(6)), epochs=start, train_amp=False)
            lunarlearn.save(source, path)
        resumed, other, tail = build()
        resumed.load_state_dict(lunarlearn.load(path))
        resumed.train(_loader(_data(6)), epochs=4, train_amp=False)
        assert tail == pytest.approx(base * factors[start:])
        np.testing.assert_array_equal(other.W.data, layer.W.data)
        np.testing.assert_array_equal(other.b.data, layer.b.data)


# Schedulers assigned or replaced while train() runs (K-692, D-151).

_K692 = pytest.mark.xfail(strict=True, reason="K-692")


def _once(trainer, event, action, epoch=0, callback=False):
    """Run an action once: at train start, or at the first given event of a zero-based epoch."""
    def run(trainer, **logs):
        if logs.get("epoch", epoch) == epoch and logs.get("batch", 0) == 0:
            action()

    if callback:
        # Callbacks of an event run after its hooks.
        extra = Callback()
        setattr(extra, event, run)
        trainer.callbacks.append(extra)
    else:
        trainer.register_hook(event, run)


def _save_every_epoch(trainer, path):
    trainer.callbacks.append(ModelCheckpoint(path, save_best_only=False))


def _first_epoch(event):
    """First epoch of a scheduler assigned at an event of epoch 0: this epoch until its batches start."""
    return 0 if event in ("on_train_start", "on_epoch_start") else 1


@pytest.mark.parametrize("callback", [False, True], ids=["hook", "callback"])
@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_batch_end", "on_epoch_end"])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
@_K692
def test_scheduler_assigned_during_training(tmp_path, owner, event, callback):
    data = _data(6)
    x, y = map(to_torch, data)
    first = _first_epoch(event)
    w, b, opt = _reference(lambda w, b: [{"params": [w]}, {"params": [b]}])
    factors = [1 if epoch < first else (epoch + 1) / 4 for epoch in range(4)]
    for factor in factors:
        opt.param_groups[0]["lr"] = _LR * factor
        opt.param_groups[1]["lr"] = _LR * (1 if owner == "parameter" else factor)
        for batch in zip(x.split(3), y.split(3), strict=True):
            _update(w, b, opt, [batch])

    results = []
    for saved in (False, True):
        trainer, layer, target, attr = _owned(owner)
        base = getattr(target, attr)
        schedule = _warmup(target, attr)
        rates = _recorded_rates(trainer, target, attr)
        _once(trainer, event, partial(setattr, target, "scheduler", schedule), callback=callback)
        if saved:
            _save_every_epoch(trainer, tmp_path / "run.npz")
        trainer.train(_loader(data), epochs=4, train_amp=False)
        assert rates == pytest.approx([base * factor for factor in factors])
        assert _epochs(schedule) == list(range(first, 4))
        _check(layer, w, b)
        results.append((layer.W.data.copy(), layer.b.data.copy()))
    for plain, with_saving in zip(*results, strict=True):
        np.testing.assert_array_equal(with_saving, plain)


@pytest.mark.parametrize("saved", [False, True])
@_K692
def test_scheduler_of_lazy_parameter(tmp_path, saved):
    """The parameter exists only from on_train_start, so nobody can assign its scheduler earlier."""
    layer = Dense(3)
    trainer = Trainer(Sequential(layer), SGD(learning_rate=_LR), CrossEntropy(eps=0))
    rates = []

    def assign(trainer, **kwargs):
        layer.W.scheduler = _warmup(layer.W, "lr_scale")

    def record(trainer, batch, **kwargs):
        if batch == 0:
            rates.append(float(layer.W.lr_scale))

    trainer.register_hook("on_train_start", assign)
    trainer.register_hook("on_batch_start", record)
    if saved:
        _save_every_epoch(trainer, tmp_path / "lazy.npz")
    assert layer.W is None
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert rates == pytest.approx([0.25, 0.5, 0.75, 1])


# The event and epoch of the change, and the first epoch that no longer steps the old scheduler.
@pytest.mark.parametrize(("event", "epoch", "start"), [
    ("on_train_start", 0, 0), ("on_epoch_start", 2, 2), ("on_batch_end", 1, 2), ("on_epoch_end", 1, 2),
])
@pytest.mark.parametrize("replacement", ["schedule", None])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
@_K692
def test_scheduler_replaced_during_training(tmp_path, owner, replacement, event, epoch, start):
    for saved in (False, True):
        trainer, _, target, attr = _owned(owner)
        initial = getattr(target, attr)
        base = float(initial)
        old = target.scheduler = _warmup(target, attr)
        created = []
        rates = _recorded_rates(trainer, target, attr)

        def replace(target=target, attr=attr, initial=initial, created=created):
            setattr(target, attr, initial)
            if replacement is not None:
                created.append(_warmup(target, attr))
            target.scheduler = created[0] if created else None

        _once(trainer, event, replace, epoch)
        if saved:
            _save_every_epoch(trainer, tmp_path / "run.npz")
        trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
        assert _epochs(old) == list(range(start))
        for new in created:
            assert _epochs(new) == list(range(start, 4))
        warmup = [base * (i + 1) / 4 for i in range(4)]
        assert rates == pytest.approx(warmup if created else warmup[:start] + [base] * (4 - start))
        assert old not in trainer.scheduler_manager.schedulers


@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_batch_end", "on_epoch_end"])
@pytest.mark.parametrize("assigned", [None, "before", "after"])
def test_manual_registration_during_training(event, assigned):
    """A scheduler that is registered by hand and also has an owner still steps once per epoch."""
    trainer, layer, target, attr = _owned("layer")
    manual = _warmup(target, attr)

    def register():
        if assigned == "before":
            layer.scheduler = manual
        trainer.scheduler_manager.register(manual)
        if assigned == "after":
            layer.scheduler = manual

    _once(trainer, event, register)
    rates = _recorded_rates(trainer, target, attr)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    first = _first_epoch(event)
    assert _epochs(manual) == list(range(first, 4))
    assert rates == pytest.approx([1.0] * first + [(i + 1) / 4 for i in range(first, 4)])


@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_batch_end", "on_epoch_end"])
@_K692
def test_step_scheduler_assigned_during_training(tmp_path, event):
    # Noam: 16**-0.5 * min((i + 1) * 4**-1.5, (i + 1)**-0.5) at the global update i. Two updates per epoch.
    start = 2 * _first_epoch(event)
    expected = [_LR] * start + [min((i + 1) / 8, (i + 1) ** -0.5) / 4 for i in range(start, 8)]
    for saved in (False, True):
        trainer, _ = _classifier()
        optimizer = trainer.optimizer
        schedule = s.Noam(optimizer, "learning_rate", model_dim=16, warmup_steps=4)
        schedule.step = Mock(wraps=schedule.step)
        rates = []
        trainer.register_hook("on_batch_end", lambda trainer, rates=rates, **kw: rates.append(float(trainer.optimizer.learning_rate)))
        _once(trainer, event, partial(setattr, optimizer, "scheduler", schedule))
        if saved:
            _save_every_epoch(trainer, tmp_path / "step.npz")
        trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
        assert rates == pytest.approx(expected)
        assert _epochs(schedule) == list(range(start, 8))


@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_batch_end", "on_epoch_end"])
@_K692
def test_metric_scheduler_assigned_during_training(tmp_path, event):
    # The model learns class 0, so the loss on labels of class 1 grows and each metric lowers the rate.
    data = np.ones((6, 2)), np.zeros(6, dtype=np.int64)
    val = np.ones((4, 2)), np.ones(4, dtype=np.int64)
    first = _first_epoch(event)
    for saved in (False, True):
        trainer, _ = _classifier()
        optimizer = trainer.optimizer
        schedule = s.ReduceLROnPlateau(optimizer, "learning_rate", patience=0, factor=0.5, threshold=0.)
        schedule.step = Mock(wraps=schedule.step)
        rates = _epoch_rates(trainer)
        _once(trainer, event, partial(setattr, optimizer, "scheduler", schedule))
        if saved:
            _save_every_epoch(trainer, tmp_path / "metric.npz")
        trainer.train(_loader(data), _loader(val), epochs=4, train_amp=False, eval_amp=False)
        metrics = [record["val_loss"] for record in trainer.history.records]
        assert metrics == sorted(metrics)
        assert _epochs(schedule) == metrics[first:]
        _, _, opt = _reference()
        oracle = ref.ReduceLROnPlateau(opt, patience=0, factor=0.5, threshold=0.)
        expected = [_LR] * (first + 1)
        for metric in metrics[first:3]:
            oracle.step(metric)
            expected.append(opt.param_groups[0]["lr"])
        assert rates == pytest.approx(expected)


@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_epoch_end"])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
@_K692
def test_resume_after_scheduler_assigned_during_training(tmp_path, owner, event):
    def start():
        trainer, layer, target, attr = _owned(owner)
        schedule = s.CosineAnnealing(target, attr, max_epochs=5)
        _once(trainer, event, partial(setattr, target, "scheduler", schedule))
        return trainer, layer, _recorded_rates(trainer, target, attr)

    data = _data(6)
    trainer, layer, rates = start()
    trainer.train(_loader(data), epochs=4, train_amp=False)
    source, _, _ = start()
    path = tmp_path / "resume.npz"
    _save_every_epoch(source, path)
    source.train(_loader(data), epochs=2, train_amp=False)

    resumed, other, target, attr = _owned(owner)
    base = float(getattr(target, attr))
    target.scheduler = s.CosineAnnealing(target, attr, max_epochs=5)
    resumed.load_state_dict(lunarlearn.load(path))
    tail = _recorded_rates(resumed, target, attr)
    resumed.train(_loader(data), epochs=4, train_amp=False)
    # Cosine annealing: base * (1 + cos(pi * epoch / 5)) / 2.
    expected = base * (1 + np.cos(np.pi * np.arange(4) / 5)) / 2
    assert rates == pytest.approx(expected)
    assert tail == rates[2:]
    np.testing.assert_array_equal(other.W.data, layer.W.data)
    np.testing.assert_array_equal(other.b.data, layer.b.data)
