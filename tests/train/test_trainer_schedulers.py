"""Compare the timing and effects of Trainer schedules with PyTorch CPU."""

from functools import partial
from itertools import permutations
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim import lr_scheduler as ref

import lunarlearn
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision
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


# Order of schedulers and registration by hand (K-694, K-695, D-152).

_WARMUP = np.arange(1, 5) / 4  # LinearWarmup with 4 epochs: (epoch + 1) / 4.
_COSINE = (1 + np.cos(np.pi * np.arange(4) / 5)) / 2  # CosineAnnealing: (1 + cos(pi * epoch / 5)) / 2.


def _cosine(target, attr):
    schedule = s.CosineAnnealing(target, attr, max_epochs=5)
    schedule.step = Mock(wraps=schedule.step)
    return schedule


def _check_rates(layer, data, rates):
    """Compare the weights with torch SGD that uses the given learning rate in each epoch."""
    x, y = map(to_torch, data)
    w, b, opt = _reference()
    for rate in rates:
        opt.param_groups[0]["lr"] = rate
        for batch in zip(x.split(3), y.split(3), strict=True):
            _update(w, b, opt, [batch])
    _check(layer, w, b)


def _holders(trainer, layer):
    return dict(optimizer=trainer.optimizer, layer=layer, parameter=layer.W)


# Trainer steps the schedulers of layers, then of parameters, then of the optimizer. The last one sets the rate.
_PAIRS = [
    ("optimizer", "layer", "optimizer"),
    ("optimizer", "parameter", "optimizer"),
    ("parameter", "layer", "parameter"),
    ("layer", "optimizer", "optimizer"),
    ("parameter", "optimizer", "optimizer"),
    ("layer", "parameter", "parameter"),
]


def _assign_two(trainer, layer, first, second):
    """Give two owners a schedule of the learning rate: at the end of epoch 0 and the start of epoch 1."""
    holders, optimizer = _holders(trainer, layer), trainer.optimizer
    schedules = _warmup(optimizer, "learning_rate"), _cosine(optimizer, "learning_rate")
    _once(trainer, "on_epoch_end", partial(setattr, holders[first], "scheduler", schedules[0]), 0)
    _once(trainer, "on_epoch_start", partial(setattr, holders[second], "scheduler", schedules[1]), 1)
    return schedules


@pytest.mark.parametrize(("first", "second", "last"), _PAIRS)
def test_two_schedulers_of_one_attribute(tmp_path, first, second, last):
    data = _data(6)
    expected = _LR * np.where(np.arange(4) == 0, 1, _WARMUP if last == first else _COSINE)
    results = []
    for saved in (False, True):
        trainer, layer = _classifier()
        schedules = _assign_two(trainer, layer, first, second)
        rates = _epoch_rates(trainer)
        if saved:
            _save_every_epoch(trainer, tmp_path / "run.npz")
        trainer.train(_loader(data), epochs=4, train_amp=False)
        assert rates == pytest.approx(expected)
        assert [_epochs(schedule) for schedule in schedules] == [[1, 2, 3]] * 2
        _check_rates(layer, data, expected)
        results.append((layer.W.data.copy(), layer.b.data.copy()))
    for plain, with_saving in zip(*results, strict=True):
        np.testing.assert_array_equal(with_saving, plain)


@pytest.mark.parametrize(("first", "second", "last"), _PAIRS)
def test_resume_with_two_schedulers_of_one_attribute(tmp_path, first, second, last):
    data = _data(6)
    trainer, layer = _classifier()
    _assign_two(trainer, layer, first, second)
    trainer.train(_loader(data), epochs=4, train_amp=False)

    source, other = _classifier()
    _assign_two(source, other, first, second)
    path = tmp_path / "resume.npz"
    _save_every_epoch(source, path)
    source.train(_loader(data), epochs=2, train_amp=False)

    resumed, other = _classifier()
    holders, optimizer = _holders(resumed, other), resumed.optimizer
    holders[first].scheduler = _warmup(optimizer, "learning_rate")
    holders[second].scheduler = _cosine(optimizer, "learning_rate")
    resumed.load_state_dict(lunarlearn.load(path))
    rates = _epoch_rates(resumed)
    resumed.train(_loader(data), epochs=4, train_amp=False)
    assert rates == pytest.approx(_LR * (_WARMUP if last == first else _COSINE)[2:])
    np.testing.assert_array_equal(other.W.data, layer.W.data)
    np.testing.assert_array_equal(other.b.data, layer.b.data)


@pytest.mark.parametrize("synced", [False, True])
def test_scheduler_order_is_fixed(synced):
    """The order follows the owners, then the registrations, for any order of assignments."""
    for order in list(permutations(range(6)))[::97]:
        trainer, layer = _classifier()
        head = Dense(3)
        head.initialize((3,))
        aux = AuxiliaryClassifier(0, head, CrossEntropy(eps=0))
        trainer.deep_supervision = DeepSupervision()
        trainer.deep_supervision.add(aux)
        manual = [_warmup(trainer.optimizer, "learning_rate") for _ in range(2)]
        owners = [(layer, "scheduler"), (layer.W, "scheduler"), (trainer.optimizer, "scheduler"),
                  (aux, "scheduler"), (head.W, "scheduler"), (trainer.deep_supervision, "global_scheduler")]
        schedules = [_warmup(trainer.optimizer, "learning_rate") for _ in owners]
        trainer.scheduler_manager.register(manual[0])
        for i in order:
            setattr(*owners[i], schedules[i])
            if synced:
                trainer.train([], epochs=0)  # Only synchronizes.
        trainer.scheduler_manager.register(manual[1])
        trainer.train([], epochs=0)
        actual = [id(schedule) for schedule in trainer.scheduler_manager.schedulers]
        assert actual == [id(schedule) for schedule in schedules + manual]


@pytest.mark.parametrize("synced", [False, True])
def test_manual_scheduler_follows_owners(synced):
    trainer, layer = _classifier()
    trainer.scheduler_manager.register(_warmup(trainer.optimizer, "learning_rate"))
    if synced:
        trainer.train([], epochs=0)
    trainer.optimizer.scheduler = _cosine(trainer.optimizer, "learning_rate")
    rates = _epoch_rates(trainer)
    data = _data(6)
    trainer.train(_loader(data), epochs=4, train_amp=False)
    assert rates == pytest.approx(_LR * _WARMUP)
    _check_rates(layer, data, _LR * _WARMUP)


@pytest.mark.parametrize("synced", [False, True])
def test_manual_schedulers_keep_registration_order(synced):
    """The last registered scheduler sets the rate, also if an owner held it for some time."""
    trainer, layer = _classifier()
    manager, optimizer = trainer.scheduler_manager, trainer.optimizer
    first, last = _cosine(optimizer, "learning_rate"), _warmup(optimizer, "learning_rate")
    layer.scheduler = last
    if synced:
        trainer.train([], epochs=0)
    manager.register(first)
    manager.register(last)
    if synced:
        trainer.train([], epochs=0)
    layer.scheduler = None
    rates = _epoch_rates(trainer)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert rates == pytest.approx(_LR * _WARMUP)
    assert _epochs(first) == _epochs(last) == [0, 1, 2, 3]


@pytest.mark.parametrize(("order", "synced", "replacement"), [
    ("before", False, None), ("before", True, None), ("after", False, None),
    ("after", True, None),
    ("before", False, "schedule"), ("before", True, "schedule"),
    ("after", False, "schedule"), ("after", True, "schedule"),
])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
def test_manual_scheduler_outlives_owner(owner, order, synced, replacement):
    trainer, _, target, attr = _owned(owner)
    base = float(getattr(target, attr))
    manual = _warmup(target, attr)
    actions = [partial(trainer.scheduler_manager.register, manual), partial(setattr, target, "scheduler", manual)]
    for action in actions if order == "before" else actions[::-1]:
        action()
        if synced:
            trainer.train([], epochs=0)
    rates = _recorded_rates(trainer, target, attr)
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    new = target.scheduler = _cosine(target, attr) if replacement else None
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert _epochs(manual) == [0, 1, 2, 3]
    assert rates == pytest.approx(base * _WARMUP)
    if new is not None:
        assert _epochs(new) == [2, 3]


def test_detached_manual_scheduler_is_not_dropped_by_saving():
    """It still runs but has no owner that would save it, so state_dict() must report it."""
    trainer, layer = _classifier()
    manual = layer.scheduler = _warmup(layer, "lr_scale")
    trainer.state_dict()
    trainer.scheduler_manager.register(manual)
    layer.scheduler = None
    with pytest.raises(ValueError, match="without an owner"):
        trainer.state_dict()
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    assert _epochs(manual) == [0, 1]


@pytest.mark.parametrize("synced", [False, True])
@pytest.mark.parametrize("owner", ["optimizer", "layer", "parameter"])
def test_auto_register_all_is_not_manual(owner, synced):
    """Only register() keeps a scheduler after its owner drops it."""
    trainer, _, target, attr = _owned(owner)
    initial = getattr(target, attr)
    base = float(initial)
    old = target.scheduler = _warmup(target, attr)
    if synced:
        trainer.train([], epochs=0)
    trainer.scheduler_manager.auto_register_all()
    rates = _recorded_rates(trainer, target, attr)
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    setattr(target, attr, initial)
    new = target.scheduler = _cosine(target, attr)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert _epochs(old) == [0, 1]
    assert _epochs(new) == [2, 3]
    assert rates == pytest.approx(base * np.array([*_WARMUP[:2], *_COSINE[2:]]))
    assert old not in trainer.scheduler_manager.schedulers


@pytest.mark.parametrize("order", ["before", "after"])
def test_manual_scheduler_outlives_owner_after_auto_register_all(order):
    trainer, layer = _classifier()
    manager = trainer.scheduler_manager
    manual = layer.scheduler = _warmup(layer, "lr_scale")
    trainer.train([], epochs=0)
    for register in (lambda: manager.register(manual), manager.auto_register_all)[::1 if order == "before" else -1]:
        register()
    layer.scheduler = None
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    assert _epochs(manual) == [0, 1]


def test_manual_scheduler_removed_from_list():
    """There is no unregister(), so removing a scheduler from the list has to stop it for good."""
    trainer, layer = _classifier()
    manual = _warmup(layer, "lr_scale")
    trainer.scheduler_manager.register(manual)
    trainer.train(_loader(_data(6)), epochs=1, train_amp=False)
    trainer.scheduler_manager.schedulers.remove(manual)
    trainer.train(_loader(_data(6)), epochs=3, train_amp=False)
    assert _epochs(manual) == [0]


# One scheduler with several owners and a registration by hand.

@pytest.mark.parametrize("registered", [None, "before", "after"])
@pytest.mark.parametrize("kind", ["epoch", "step", "metric"])
def test_shared_scheduler_steps_once(tmp_path, kind, registered):
    # The model learns class 0, so the loss on labels of class 1 grows and each metric lowers the rate.
    data = np.ones((9, 2)), np.zeros(9, dtype=np.int64)
    val = np.ones((4, 2)), np.ones(4, dtype=np.int64)

    def build():
        trainer, layer = _classifier()
        trainer.gradient_options["accumulation_steps"] = 2  # Three batches make two updates per epoch.
        optimizer, manager = trainer.optimizer, trainer.scheduler_manager
        if kind == "epoch":
            schedule = _cosine(optimizer, "learning_rate")
        elif kind == "step":
            schedule = s.Noam(optimizer, "learning_rate", model_dim=16, warmup_steps=4)
        else:
            schedule = s.ReduceLROnPlateau(optimizer, "learning_rate", patience=0, factor=0.5, threshold=0.)
        schedule.step = Mock(wraps=schedule.step)
        if registered == "before":
            manager.register(schedule)
        for owner in _holders(trainer, layer).values():
            owner.scheduler = schedule
        if registered == "after":
            trainer.train([], epochs=0)
            manager.register(schedule)
        manager.auto_register_all()
        rates = []
        trainer.register_hook("on_batch_end", lambda trainer, **kw: rates.append(float(trainer.optimizer.learning_rate)))
        return trainer, layer, schedule, rates

    def run(trainer, epochs):
        trainer.train(_loader(data), _loader(val), epochs=epochs, train_amp=False, eval_amp=False)

    trainer, layer, schedule, rates = build()
    run(trainer, 4)
    metrics = [record["val_loss"] for record in trainer.history.records]
    assert metrics == sorted(metrics)
    steps = dict(epoch=[0, 1, 2, 3], step=list(range(8)), metric=metrics)[kind]
    assert _epochs(schedule) == steps
    if kind == "epoch":
        expected = np.repeat(_LR * _COSINE, 3)
    elif kind == "step":
        # Noam: 16**-0.5 * min((i + 1) * 4**-1.5, (i + 1)**-0.5) at the update i of batches (0, 1) and (2,).
        noam = [min((i + 1) / 8, (i + 1) ** -0.5) / 4 for i in range(8)]
        expected = np.repeat(noam, [2, 1] * 4)
    else:
        expected = np.repeat(_LR * np.array([1, 1, 0.5, 0.25]), 3)
    assert rates == pytest.approx(expected)

    path = tmp_path / "shared.npz"
    source, _, _, _ = build()
    _save_every_epoch(source, path)
    run(source, 2)
    resumed, other, schedule, tail = build()
    resumed.load_state_dict(lunarlearn.load(path))
    run(resumed, 4)
    assert _epochs(schedule) == steps[len(steps) // 2:]
    assert tail == rates[6:]
    np.testing.assert_array_equal(other.W.data, layer.W.data)
    np.testing.assert_array_equal(other.b.data, layer.b.data)


@pytest.mark.parametrize("synced", [False, True])
def test_order_with_attached_optimizers(synced):
    """Layers, their optimizers, parameters, their optimizers, the main optimizer, then each head after its classifier."""
    trainer, layer = _classifier()
    optimizer = trainer.optimizer
    layer.optimizer, layer.W.optimizer = SGD(learning_rate=_LR), SGD(learning_rate=_LR)
    trainer.deep_supervision = DeepSupervision()
    owners = [layer, layer.optimizer, layer.W, layer.b, layer.W.optimizer, optimizer]
    for _ in range(2):
        head = Dense(3)
        head.initialize((3,))
        head.optimizer = SGD(learning_rate=_LR)
        aux = AuxiliaryClassifier(0, head, CrossEntropy(eps=0))
        trainer.deep_supervision.add(aux)
        owners += [aux, head, head.optimizer, head.W]
    # Equal settings, so schedulers have to be told apart by identity.
    schedules = [s.CosineAnnealing(optimizer, "learning_rate", max_epochs=5) for _ in owners]
    for owner, schedule in reversed(list(zip(owners, schedules, strict=True))):
        owner.scheduler = schedule
        if synced:
            trainer.train([], epochs=0)  # Only synchronizes.
    trainer.train([], epochs=0)
    actual = [id(schedule) for schedule in trainer.scheduler_manager.schedulers]
    assert actual == [id(schedule) for schedule in schedules]


@pytest.mark.parametrize("owner", ["layer", "parameter"])
def test_auto_register_all_is_not_manual_for_attached_optimizers(owner):
    trainer, layer = _classifier()
    holder = layer if owner == "layer" else layer.W
    optimizer = holder.optimizer = SGD(learning_rate=_LR)
    old = optimizer.scheduler = _warmup(optimizer, "learning_rate")
    trainer.scheduler_manager.auto_register_all()
    optimizer.scheduler = None
    trainer.train(_loader(_data(6)), epochs=2, train_amp=False)
    assert _epochs(old) == []
    assert trainer.scheduler_manager.schedulers == []


def test_repeated_registration_keeps_its_place():
    """register() adds a scheduler once, so calling it again does not make its rate win."""
    trainer, layer = _classifier()
    first, last = _cosine(trainer.optimizer, "learning_rate"), _warmup(trainer.optimizer, "learning_rate")
    for schedule in (first, last, first):
        trainer.scheduler_manager.register(schedule)
    rates = _epoch_rates(trainer)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    assert rates == pytest.approx(_LR * _WARMUP)
    assert _epochs(first) == _epochs(last) == [0, 1, 2, 3]


@pytest.mark.parametrize("shared", [False, True], ids=["three-attributes", "one-attribute"])
def test_step_plateau_and_adas_together(tmp_path, shared):
    """Compare the weights with torch. The validation loss grows, so each metric after the first is a miss."""
    data = np.ones((6, 2)), np.zeros(6, dtype=np.int64)
    val = np.ones((4, 2)), np.ones(4, dtype=np.int64)
    # Noam: 16**-0.5 * min((i + 1) * 4**-1.5, (i + 1)**-0.5) at the global update i. Two updates per epoch.
    noam = np.array([min((i + 1) / 8, (i + 1) ** -0.5) / 4 for i in range(8)]).reshape(4, 2)
    halves, cuts = 0.5 ** np.array([0, 0, 1, 2]), 0.7 ** np.array([0, 0, 1, 2])

    def build():
        trainer, layer = _classifier()
        optimizer = trainer.optimizer
        targets = [(optimizer, "learning_rate")] * 2 if shared else [(layer, "lr_scale"), (layer.W, "lr_scale")]
        layer.scheduler = s.ReduceLROnPlateau(*targets[0], patience=0, factor=0.5, threshold=0.)
        layer.W.scheduler = s.AdaS(*targets[1], patience=1, factor_up=1., factor_down=0.7, max_value=1.)
        optimizer.scheduler = s.Noam(optimizer, "learning_rate", model_dim=16, warmup_steps=4)
        for owner in (layer, layer.W, optimizer):
            owner.scheduler.step = Mock(wraps=owner.scheduler.step)
        rates = []
        trainer.register_hook("on_batch_end", lambda trainer, **kw: rates.append(float(trainer.optimizer.learning_rate)))
        return trainer, layer, rates

    def run(trainer, epochs):
        trainer.train(_loader(data), _loader(val), epochs=epochs, train_amp=False, eval_amp=False)

    x, y = map(to_torch, data)
    w, b, opt = _reference(lambda w, b: [{"params": [w]}, {"params": [b]}])
    for epoch in range(4):
        for i, batch in enumerate(zip(x.split(3), y.split(3), strict=True)):
            # With one attribute, Noam replaces the rates left by the metric schedulers before each update.
            opt.param_groups[0]["lr"] = noam[epoch, i] * (1 if shared else cuts[epoch])
            opt.param_groups[1]["lr"] = noam[epoch, i] * (1 if shared else halves[epoch])
            _update(w, b, opt, [batch])

    path = tmp_path / "three.npz"
    trainer, layer, rates = build()
    run(trainer, 4)
    metrics = [record["val_loss"] for record in trainer.history.records]
    assert metrics == sorted(metrics)
    assert rates == pytest.approx(noam.ravel())
    assert _epochs(layer.scheduler) == _epochs(layer.W.scheduler) == metrics
    assert _epochs(trainer.optimizer.scheduler) == list(range(8))
    # History records the rate after both metric schedulers, each of which multiplies it on a miss.
    after = noam[:, 1] * (np.array([1, 0.35, 0.35, 0.35]) if shared else 1)
    assert [float(record["lr"]) for record in trainer.history.records] == pytest.approx(after)
    _check(layer, w, b)

    source, saved, _ = build()
    _save_every_epoch(source, path)
    run(source, 2)
    resumed, other, tail = build()
    resumed.load_state_dict(lunarlearn.load(path))
    run(resumed, 4)
    run(source, 4)
    assert tail == rates[4:]
    for actual in (saved, other):
        np.testing.assert_array_equal(actual.W.data, layer.W.data)
        np.testing.assert_array_equal(actual.b.data, layer.b.data)


def test_manual_registration_adds_nothing_to_state():
    """Files saved before registrations were remembered must still load, so the state has the documented fields only."""
    trainer, layer = _classifier()
    layer.scheduler = _warmup(layer, "lr_scale")
    trainer.scheduler_manager.register(layer.scheduler)
    trainer.train(_loader(_data(6)), epochs=1, train_amp=False)
    assert trainer.state_dict().keys() == {
        "_type", "model", "optimizer", "trained_epochs", "trained_steps", "history",
        "gradient_options", "gradient_processor", "amp_scaler", "rng"}


# Auxiliary heads that are plain functions (K-696).

def _with_function_head(kind):
    first, last, inner = Dense(4, activation="tanh"), Dense(3), Dense(3)
    rng = np.random.default_rng(7)
    for layer, inputs in ((first, 2), (last, 4), (inner, 4)):
        layer.initialize((inputs,))
        layer.W.data[...] = rng.normal(size=layer.W.shape)
        layer.b.data[...] = rng.normal(size=layer.b.shape)
    trainer = Trainer(Sequential(first, last), SGD(learning_rate=_LR), CrossEntropy(eps=0))
    head = dict(function=lambda x: inner(x), method=inner.forward)[kind]
    aux = AuxiliaryClassifier(0, head, CrossEntropy(eps=0), weight=0.8)
    aux.scheduler = _warmup(aux, "weight")
    trainer.deep_supervision = DeepSupervision(global_weight=0.5)
    trainer.deep_supervision.add(aux)
    return trainer, (first, last, inner), aux


@pytest.mark.parametrize("kind", ["function", "method"])
def test_function_head(kind):
    data = _data(6)
    x, y = map(to_torch, data)
    trainer, layers, aux = _with_function_head(kind)
    first, last, inner = layers
    # Trainer cannot see the layer inside the function, so it neither schedules nor updates it.
    inner.scheduler = _warmup(inner, "lr_scale")
    w1, b1, w2, b2 = params = [to_torch(p, requires_grad=True) for layer in (first, last) for p in (layer.W, layer.b)]
    fixed = [to_torch(p) for p in (inner.W, inner.b)]
    opt = torch.optim.SGD(params, lr=_LR)
    grads, step = [], trainer.optimizer.step

    def record(parameters):
        grads.append([p.grad.copy() for layer in (first, last) for p in (layer.W, layer.b)])
        step(parameters)

    trainer.optimizer.step = record
    trainer.train(_loader(data), epochs=3, train_amp=False)
    expected_losses, i = [], 0
    for factor in _WARMUP[:3]:
        losses = []
        for inputs, labels in zip(x.split(3), y.split(3), strict=True):
            opt.zero_grad()
            hidden = torch.tanh(F.linear(inputs, w1, b1.flatten()))
            loss = F.cross_entropy(F.linear(hidden, w2, b2.flatten()), labels)
            loss = loss + 0.5 * 0.8 * factor * F.cross_entropy(F.linear(hidden, fixed[0], fixed[1].flatten()), labels)
            loss.backward()
            for actual, param in zip(grads[i], params, strict=True):
                assert_close_torch(actual, param.grad)
            opt.step()
            losses.append(loss.item())
            i += 1
        expected_losses.append(np.mean(losses))
    assert len(grads) == i
    assert [record["loss"] for record in trainer.history.records] == pytest.approx(expected_losses)
    for actual, param in zip([p for layer in (first, last) for p in (layer.W, layer.b)], params, strict=True):
        assert_close_torch(actual.data, param)
    for actual, param in zip((inner.W, inner.b), fixed, strict=True):
        assert_close_torch(actual.data, param)
    assert _epochs(aux.scheduler) == [0, 1, 2] and _epochs(inner.scheduler) == []

    source, _, _ = _with_function_head(kind)
    source.train(_loader(data), epochs=2, train_amp=False)
    resumed, others, _ = _with_function_head(kind)
    resumed.load_state_dict(source.state_dict())  # The destination supplies its own callable.
    resumed.train(_loader(data), epochs=3, train_amp=False)
    for actual, expected in zip(others, layers, strict=True):
        np.testing.assert_array_equal(actual.W.data, expected.W.data)
        np.testing.assert_array_equal(actual.b.data, expected.b.data)


@pytest.mark.parametrize("kind", ["function", "method"])
@pytest.mark.parametrize("storage", ["memory", "save", "checkpoint"])
def test_resume_callable_head(tmp_path, kind, storage):
    loader = _loader(_data(6))
    whole, expected, _ = _with_function_head(kind)
    whole.train(loader, epochs=3, train_amp=False)
    source, _, _ = _with_function_head(kind)
    path = tmp_path / "callable.npz"
    if storage == "checkpoint":
        source.register_callbacks(ModelCheckpoint(path, monitor="loss", save_best_only=False))
    source.train(loader, epochs=2, train_amp=False)
    if storage == "save":
        lunarlearn.save(source, path)
    state = source.state_dict() if storage == "memory" else lunarlearn.load(path)
    resumed, layers, aux = _with_function_head(kind)
    head = aux.head
    resumed.load_state_dict(state)
    assert aux.head is head
    assert "head" not in state["deep_supervision"]["classifiers"][0]
    resumed.train(loader, epochs=3, train_amp=False)
    for actual, reference in zip(layers, expected, strict=True):
        np.testing.assert_array_equal(actual.W.data, reference.W.data)
        np.testing.assert_array_equal(actual.b.data, reference.b.data)


def test_resume_mixed_heads(tmp_path):
    """A module head between two functions: the file keeps its weights and position, each function stays the caller's."""
    def build(seed):
        rng = np.random.default_rng(seed)
        layers = [Dense(4, activation="tanh"), Dense(3), Dense(3), Dense(3), Dense(3)]
        for layer, inputs in zip(layers, (2, 4, 4, 4, 4), strict=True):
            layer.initialize((inputs,))
            layer.W.data[...] = rng.normal(size=layer.W.shape)
        first, last, inner, module, listed = layers
        inner.W.data[...] = 0.5  # The caller supplies the same function, so also its weights.
        trainer = Trainer(Sequential(first, last), SGD(learning_rate=_LR), CrossEntropy(eps=0))
        trainer.deep_supervision = DeepSupervision()
        for head in (inner.forward, module, lambda x: inner(x), [listed]):
            trainer.deep_supervision.add(AuxiliaryClassifier(0, head, CrossEntropy(eps=0)))
        return trainer, layers

    loader, path = _loader(_data(6)), tmp_path / "mixed.npz"
    source, expected = build(7)
    source.train(loader, epochs=2, train_amp=False)
    lunarlearn.save(source, path)
    source.train(loader, epochs=4, train_amp=False)
    resumed, layers = build(8)
    heads = [aux.head for aux in resumed.deep_supervision.classifiers]
    state = lunarlearn.load(path)
    assert ["head" in aux for aux in state["deep_supervision"]["classifiers"]] == [False, True, False, True]
    resumed.load_state_dict(state)
    assert all(aux.head is head for aux, head in zip(resumed.deep_supervision.classifiers, heads, strict=True))
    resumed.train(loader, epochs=4, train_amp=False)
    for actual, reference in zip(layers, expected, strict=True):
        np.testing.assert_array_equal(actual.W.data, reference.W.data)
        np.testing.assert_array_equal(actual.b.data, reference.b.data)


@pytest.mark.parametrize("action,snapshot", [
    ("register", False),
    ("auto", False),
    ("sync", False), ("register", True), ("auto", True), ("sync", True),
])
def test_scheduler_readded_before_sync(action, snapshot):
    trainer, layer = _classifier()
    manager, optimizer = trainer.scheduler_manager, trainer.optimizer
    a = layer.scheduler = _cosine(optimizer, "learning_rate")
    b = optimizer.scheduler = _warmup(optimizer, "learning_rate")
    manager.register(a)
    manager.register(b)

    def remove():
        manager.schedulers.remove(a)
        if snapshot:
            trainer.state_dict()

    def readd():
        if action == "register":
            manager.register(a)
        elif action == "auto":
            manager.auto_register_all()
        else:
            return  # Still owned during the next synchronization.
        detach()

    def detach():
        layer.scheduler = optimizer.scheduler = None

    _once(trainer, "on_epoch_end", remove)
    _once(trainer, "on_epoch_start", readd, 1)
    _once(trainer, "on_epoch_end", detach, 1)
    rates = _epoch_rates(trainer)
    trainer.train(_loader(_data(6)), epochs=4, train_amp=False)
    expected = _WARMUP.copy()
    if action == "register":
        expected[1:] = _COSINE[1:]
    assert rates == pytest.approx(_LR * expected)
    assert _epochs(a) == {"register": [0, 1, 2, 3], "auto": [0], "sync": [0, 1]}[action]
    assert _epochs(b) == [0, 1, 2, 3]
