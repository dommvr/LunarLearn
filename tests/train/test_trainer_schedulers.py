"""Compare the timing and effects of Trainer schedules with PyTorch CPU."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim import lr_scheduler as ref

import lunarlearn
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.droppath import DropPath
from lunarlearn.nn.optim import schedulers as s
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
@pytest.mark.xfail(strict=True, reason="K-657")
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
@pytest.mark.xfail(strict=True, reason="K-657")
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
@pytest.mark.xfail(strict=True, reason="K-657")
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
