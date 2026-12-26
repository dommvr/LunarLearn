"""Auxiliary losses and joint SGD updates against independent PyTorch graphs."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.optim.schedulers import FixedStep, LinearWarmup
from lunarlearn.train.scheduler_manager import SchedulerManager
from lunarlearn.train.trainer import Trainer
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def _batch(n):
    x = Tensor(np.random.randn(n, 4).astype(backend.DTYPE), requires_grad=True)
    return x, Tensor(np.arange(n) % 3, dtype="int64")


def _heads(levels=("early", 1)):
    first, second = Dense(3), Dense(3)
    ds = DeepSupervision(global_weight=0.6)
    ds.add([
        AuxiliaryClassifier(levels[0], [first], CrossEntropy(eps=0), weight=0.25),
        AuxiliaryClassifier(levels[1], second, CrossEntropy(eps=0), weight=0.75),
    ])
    return ds, (first, second)


def _linear(x, params):
    w, b = params
    return F.linear(x, w, b.flatten())


def _weights(layer):
    return [to_torch(p, requires_grad=True) for p in (layer.W, layer.b)]


def _check_losses(levels, as_list):
    ds, heads = _heads(levels)
    for n in (5, 1):
        for head in heads:
            head.zero_grad()
        x, y = _batch(n)
        z = Tensor(np.random.randn(n, 2).astype(backend.DTYPE), requires_grad=True)
        acts = [x, z] if as_list else {"early": x, "late": z}
        total, details = ds(acts, y)
        assert total.device == backend.get_device() and total.data.dtype == backend.DTYPE
        assert set(details) == set(levels)
        pairs = []
        expected = 0
        for level, head, act, weight in zip(levels, heads, (x, z), (0.25, 0.75), strict=True):
            ref = to_torch(act, requires_grad=True)
            params = _weights(head)
            loss = weight * F.cross_entropy(_linear(ref, params), to_torch(y))
            assert_close_torch(details[level], loss)
            expected += 0.6 * loss
            pairs.extend(zip((act, head.W, head.b), (ref, *params), strict=True))
        assert_close_torch(total, expected)
        with backend.no_grad():
            assert_close_torch(ds(acts, y, return_each_loss=False), expected)
        total.backward()
        expected.backward()
        for p, t in pairs:
            assert isinstance(p.data, backend.xp.ndarray) and p.data.dtype == backend.DTYPE
            assert p.grad is not None and t.grad is not None
            assert_close_torch(p.grad, t.grad)


@pytest.mark.parametrize("levels, as_list", [(("early", "late"), False), ((0, 1), False), ((0, 1), True)])
def test_weighted_losses(lunar, levels, as_list):
    _check_losses(levels, as_list)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_gpu(ops_backend):
    backend.set_dtype("float32")
    _check_losses(("early", 1), False)


@pytest.mark.parametrize("level", ["late", 1])
def test_auxiliary_forward(ops_backend, level):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    head = Dense(3)
    aux = AuxiliaryClassifier(level, head, CrossEntropy(eps=0), weight=0.35)
    x, y = _batch(4)
    loss = aux.forward({"early": x * 2, "late": x}, y)
    ref = to_torch(x, requires_grad=True)
    params = _weights(head)
    expected = 0.35 * F.cross_entropy(_linear(ref, params), to_torch(y))
    assert loss.device == backend.get_device() and loss.data.dtype == backend.DTYPE
    assert_close_torch(loss, expected)
    loss.backward()
    expected.backward()
    for p, t in zip((x, head.W, head.b), (ref, *params), strict=True):
        assert isinstance(p.data, backend.xp.ndarray) and p.data.dtype == backend.DTYPE
        assert_close_torch(p.grad, t.grad)


def test_head_schedule(lunar):
    ds = DeepSupervision()
    head = Dense(3)
    aux = AuxiliaryClassifier(0, head, CrossEntropy(eps=0), weight=0.8)
    aux.scheduler = FixedStep(aux, "weight", milestone=2, decay_rate=1)
    ds.add(aux)
    manager = SchedulerManager(deep_supervision=ds)
    manager.auto_register_all()
    x, y = _batch(3)
    loss = F.cross_entropy(to_torch(head(x)), to_torch(y))
    for epoch, weight in enumerate((0.8, 0.8, 0.4)):
        manager.step(epoch=epoch)
        assert_close_torch(aux.forward([x], y), weight * loss)


def test_modes(lunar):
    ds, heads = _heads()
    ds.eval()
    assert all(not m.training for m in (*ds.classifiers, *heads))
    ds.train()
    x, y = _batch(3)
    ds({"early": x, "late": 2 * x}, y)
    assert all(m.training for m in (*ds.classifiers, *heads))


def test_parameters_and_settings(lunar):
    ds, heads = _heads()
    for head in heads:
        head.set_param("W", frozen=True, lr_scale=0.25)
        head.set_param("b", decay_exempt=True)
        head(_batch(2)[0])
        assert head.W.frozen and head.W.lr_scale == 0.25 and head.b.decay_exempt
    assert {id(p) for p in ds.parameters()} == {id(p) for h in heads for p in (h.W, h.b)}


def test_restore(lunar):
    ds, heads = _heads()
    x, y = _batch(4)
    acts = {"early": x, "late": x * 2}
    with backend.no_grad():
        expected, losses = ds(acts, y)
        clone, restored = _heads()
        state = ds.state_dict()
        for head in heads:
            head.W.data.fill(0)
        clone.load_state_dict(state)
        actual, details = clone(acts, y)
        assert_close_torch(actual, expected)
        for level in losses:
            assert_close_torch(details[level], losses[level])
        assert len(clone.parameters()) == 2 * len(restored)


def _trainer(widths=(5, 4), lr=0.1):
    first, second = (Dense(nodes, activation="tanh") for nodes in widths)
    final = Dense(3)
    first.name = "early"
    trainer = Trainer(Sequential(first, second, final), SGD(lr), CrossEntropy(eps=0))
    ds, heads = _heads()
    trainer.deep_supervision = ds
    return trainer, (first, second, final, *heads)


@pytest.fixture
def training(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    return _trainer()


@pytest.mark.parametrize("accumulation, clip", [(1, None), (2, None), (2, 0.05)])
def test_two_steps(training, accumulation, clip):
    trainer, layers = training
    trainer.deep_supervision.eval()
    trainer.gradient_options.update(accumulation_steps=accumulation, clip_norm=clip)
    batches = [_batch(n) for n in ((4, 2) if accumulation == 1 else (4, 3, 2))]
    with backend.no_grad():
        _, acts = trainer.model(batches[0][0], return_activations=True)
        for head, act in zip(layers[3:], acts[:2], strict=True):
            head(act)

    weights = [_weights(layer) for layer in layers]
    params = [p for pair in weights for p in pair]
    optimizer = torch.optim.SGD(params, lr=0.1)
    initial = [p.detach().clone() for p in params]
    snapshots = []
    for i in range(0, len(batches), accumulation):
        group = batches[i:i + accumulation]
        optimizer.zero_grad()
        for x, y in group:
            target = to_torch(y)
            a = torch.tanh(_linear(to_torch(x), weights[0]))
            b = torch.tanh(_linear(a, weights[1]))
            main = F.cross_entropy(_linear(b, weights[2]), target)
            early = F.cross_entropy(_linear(a, weights[3]), target)
            late = F.cross_entropy(_linear(b, weights[4]), target)
            ((main + 0.6 * (0.25 * early + 0.75 * late)) / len(group)).backward()
        if clip is not None:
            assert torch.nn.utils.clip_grad_norm_(params, clip) > clip
        optimizer.step()
        snapshots.append([p.detach().clone() for p in params])

    def check_step(index):
        actual = [p for layer in layers for p in (layer.W, layer.b)]
        for p, expected in zip(actual, snapshots[index], strict=True):
            assert_close_torch(p, expected)

    def after_batch(trainer, batch, **kwargs):
        if batch == accumulation - 1:
            check_step(0)

    trainer.register_hook("on_batch_end", after_batch)
    trainer.train(batches, train_amp=False)
    assert all(head.training for head in layers[3:])
    check_step(1)
    assert all(not torch.equal(p, q) for p, q in zip(initial, params, strict=True))


# K-403 masks missing schedule registration in Trainer (K-497).
def test_trainer_schedules(training):
    trainer, _ = training
    ds = trainer.deep_supervision
    aux = ds.classifiers[0]
    aux.scheduler = FixedStep(aux, "weight", milestone=1, decay_rate=1)
    ds.global_scheduler = FixedStep(ds, "global_weight", milestone=1, decay_rate=2)
    trainer.train([_batch(4)], epochs=2, train_amp=False)
    assert float(aux.weight) == pytest.approx(0.125)
    assert float(ds.global_weight) == pytest.approx(0.2)


@pytest.mark.slow
def test_overfit_batch(training):
    # Wide layers separate six random points from almost any start. With widths (5, 4) and
    # lr=0.1 the slowest head stayed above the threshold for 6 of 20 seeds after 800 steps.
    trainer, layers = _trainer(widths=(32, 32), lr=0.5)
    x, y = _batch(6)
    trainer.train([(x, y)] * 400, train_amp=False)
    with backend.no_grad():
        logits, acts = trainer.model(x, return_activations=True)
        for out in (logits, layers[3](acts[0]), layers[4](acts[1])):
            assert F.cross_entropy(to_torch(out), to_torch(y)).item() < 0.15


# Review F3.18N-C (D-076): shared heads, repeated train calls and AMP.


def _joint_sgd(weights, heads, batches, accumulation=1, clip=None, scales=()):
    """Update torch parameters in place by SGD on main + 0.6 * (0.25 * early + 0.75 * late).

    scales holds pairs of a parameter and the factor of its learning rate.
    """
    # A head shared with the model appears once, so it gets one summed update.
    params = list({id(p): p for pair in (*weights, *heads) for p in pair}.values())
    factors = {id(p): factor for p, factor in scales}
    optimizer = torch.optim.SGD([{"params": [p], "lr": 0.1 * factors.get(id(p), 1)} for p in params])
    for i in range(0, len(batches), accumulation):
        group = batches[i:i + accumulation]
        optimizer.zero_grad()
        for x, y in group:
            target = to_torch(y)
            a = torch.tanh(_linear(to_torch(x, dtype=torch.float64), weights[0]))
            b = torch.tanh(_linear(a, weights[1]))
            main = F.cross_entropy(_linear(b, weights[2]), target)
            early = F.cross_entropy(_linear(a, heads[0]), target)
            late = F.cross_entropy(_linear(b, heads[1]), target)
            ((main + 0.6 * (0.25 * early + 0.75 * late)) / len(group)).backward()
        if clip is not None:
            assert torch.nn.utils.clip_grad_norm_(params, clip) > clip
        optimizer.step()


def _initialized(trainer, layers, x):
    with backend.no_grad():
        _, acts = trainer.model(x, return_activations=True)
        for aux, act in zip(trainer.deep_supervision.classifiers, acts[:2], strict=True):
            aux.head(act)
    return [[to_torch(p, dtype=torch.float64, requires_grad=True) for p in (layer.W, layer.b)] for layer in layers]


def test_shared_head(training):
    # The final layer also classifies the four early features, so it gets one summed update.
    first, second, final, late = Dense(4, activation="tanh"), Dense(4, activation="tanh"), Dense(3), Dense(3)
    first.name = "early"
    trainer = Trainer(Sequential(first, second, final), SGD(0.1), CrossEntropy(eps=0))
    trainer.deep_supervision = DeepSupervision(global_weight=0.6)
    trainer.deep_supervision.add([
        AuxiliaryClassifier("early", final, CrossEntropy(eps=0), weight=0.25),
        AuxiliaryClassifier(1, late, CrossEntropy(eps=0), weight=0.75),
    ])
    trainer.gradient_options.update(clip_norm=0.05)
    batches = [_batch(n) for n in (4, 3, 2)]
    weights = _initialized(trainer, (first, second, final, late), batches[0][0])
    _joint_sgd(weights[:3], (weights[2], weights[3]), batches, clip=0.05)
    trainer.train(batches, train_amp=False)
    for layer, expected in zip((first, second, final, late), weights, strict=True):
        assert_close_torch(layer.W, expected[0])
        assert_close_torch(layer.b, expected[1])


class _Recorder:
    """Epoch schedule that records each step it receives."""

    mode = "epoch"

    def __init__(self):
        self.epochs = []

    def step(self, epoch):
        self.epochs.append(epoch)


def test_schedules_step_once_across_calls(training):
    trainer, _ = training
    ds = trainer.deep_supervision
    head, overall = _Recorder(), _Recorder()
    ds.classifiers[0].scheduler = head
    ds.global_scheduler = overall
    trainer.train([_batch(4)], epochs=1, train_amp=False)
    trainer.train([_batch(4)], epochs=3, train_amp=False)
    assert head.epochs == [0, 1, 2] and overall.epochs == [0, 1, 2]


def test_replaced_schedules_stop(training):
    trainer, _ = training
    ds = trainer.deep_supervision
    old, new = (_Recorder(), _Recorder()), (_Recorder(), _Recorder())
    for (head, overall), epochs in ((old, 1), (new, 3)):
        ds.classifiers[0].scheduler = head
        ds.global_scheduler = overall
        trainer.train([_batch(4)], epochs=epochs, train_amp=False)
    assert [schedule.epochs for schedule in old] == [[0]] * 2
    assert [schedule.epochs for schedule in new] == [[1, 2]] * 2


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("mixed", [False, True])
def test_gpu_training(ops_backend, monkeypatch, mixed):
    backend.set_dtype("float32")
    backend.set_mixed_precision(mixed)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    trainer, layers = _trainer()
    trainer.gradient_options.update(accumulation_steps=2)
    batches = [_batch(8) for _ in range(10)]
    weights = _initialized(trainer, layers, batches[0][0])
    _joint_sgd(weights[:3], weights[3:], batches, accumulation=2)
    trainer.train(batches, train_amp=mixed)
    # float16 keeps 11 significant bits (relative error 2**-11 ~ 5e-4). Five SGD steps with lr 0.1
    # and gradients below 1 move each weight by at most 5 * 0.1 * 5e-4 ~ 2.5e-4 from float64.
    atol = 1e-3 if mixed else None
    for layer, expected in zip(layers, weights, strict=True):
        assert_close_torch(layer.W, expected[0], atol=atol)
        assert_close_torch(layer.b, expected[1], atol=atol)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_head_after_backend_change(lunar, device):
    aux = AuxiliaryClassifier(0, Dense(3), CrossEntropy(eps=0), weight=0.35)
    if device == "gpu":
        backend.use_gpu()
    backend.set_dtype("float32")
    x, y = _batch(4)
    loss = aux([x], y)
    assert loss.device == device
    assert isinstance(loss.data, backend.xp.ndarray)
    assert loss.data.dtype == np.float32


def test_auxiliary_checkpoint_keeps_destination_loss(lunar, tmp_path):
    import lunarlearn

    def build():
        aux = AuxiliaryClassifier(0, Dense(3), CrossEntropy(eps=0), weight=0.8)
        aux.scheduler = FixedStep(aux, "weight", milestone=2, decay_rate=1)
        ds = DeepSupervision()
        ds.add(aux)
        aux.head(x)
        return ds, aux

    x, _ = _batch(4)
    source, head = build()
    head.scheduler.step(2)
    path = tmp_path / "heads.npz"
    lunarlearn.save(source, path)
    state = lunarlearn.load(path)
    assert "loss_fn" not in state["classifiers"][0]
    target, other = build()
    loss = other.loss_fn
    target.load_state_dict(state, strict=True)
    assert other.loss_fn is loss
    assert other.weight == head.weight == 0.4
    np.testing.assert_equal(target.state_dict(), source.state_dict())
    for _ in range(2):
        head.scheduler.step()
        other.scheduler.step()
        assert other.weight == head.weight


# Schedulers of layers and parameters inside the heads (K-693, D-151).

@pytest.mark.parametrize("resume", [False, True], ids=["whole", "resumed"])
@pytest.mark.parametrize("position", [0, 1], ids=["early", "late"])
@pytest.mark.parametrize("owner", ["layer", "W", "b"])
def test_schedules_inside_heads(training, tmp_path, owner, position, resume):
    import lunarlearn

    batch = _batch(6)
    trainer, layers = training
    weights = _initialized(trainer, layers, batch[0])
    initial = trainer.state_dict()
    path = tmp_path / "heads.npz"
    rates = []

    def build():
        trainer, layers = _trainer()
        _initialized(trainer, layers, batch[0])
        trainer.load_state_dict(initial)
        head = layers[3 + position]
        target = head if owner == "layer" else getattr(head, owner)
        target.scheduler = LinearWarmup(target, "lr_scale", warmup_epochs=4, total_epochs=8)
        trainer.register_hook("on_batch_start", lambda trainer, **kwargs: rates.append(float(target.lr_scale)))
        return trainer, layers

    trainer, layers = build()
    if resume:
        trainer.train([batch], epochs=2, train_amp=False)
        lunarlearn.save(trainer, path)
        trainer, layers = build()
        trainer.load_state_dict(lunarlearn.load(path))
    trainer.train([batch], epochs=4, train_amp=False)
    assert rates == pytest.approx([0.25, 0.5, 0.75, 1])

    w, b = weights[3 + position]
    scheduled = {"layer": (w, b), "W": (w,), "b": (b,)}[owner]
    for epoch in range(4):
        _joint_sgd(weights[:3], weights[3:], [batch], scales=[(p, (epoch + 1) / 4) for p in scheduled])
    for layer, expected in zip(layers, weights, strict=True):
        assert_close_torch(layer.W, expected[0])
        assert_close_torch(layer.b, expected[1])


@pytest.mark.parametrize("shared", ["head", "model"])
def test_schedules_of_shared_head_step_once(training, shared):
    first, second, final, late = Dense(4, activation="tanh"), Dense(4, activation="tanh"), Dense(3), Dense(3)
    trainer = Trainer(Sequential(first, second, final), SGD(0.1), CrossEntropy(eps=0))
    trainer.deep_supervision = DeepSupervision(global_weight=0.6)
    head = late if shared == "head" else final
    trainer.deep_supervision.add([
        AuxiliaryClassifier(0, head, CrossEntropy(eps=0), weight=0.25),
        AuxiliaryClassifier(1, late, CrossEntropy(eps=0), weight=0.75),
    ])
    batch = _batch(4)
    weights = _initialized(trainer, (first, second, final, late), batch[0])
    head.scheduler, head.W.scheduler = _Recorder(), _Recorder()
    trainer.train([batch], epochs=1, train_amp=False)
    trainer.train([batch], epochs=3, train_amp=False)
    assert head.scheduler.epochs == [0, 1, 2] and head.W.scheduler.epochs == [0, 1, 2]
    _joint_sgd(weights[:3], (weights[3 if shared == "head" else 2], weights[3]), [batch] * 3)
    for layer, expected in zip((first, second, final, late), weights, strict=True):
        assert_close_torch(layer.W, expected[0])
        assert_close_torch(layer.b, expected[1])


def test_manager_collects_shared_head_once(lunar):
    """SchedulerManager also works without a Trainer, which removes repeated schedulers itself."""
    head = Dense(3)
    head(_batch(2)[0])
    ds = DeepSupervision()
    ds.add([AuxiliaryClassifier(level, head, CrossEntropy(eps=0)) for level in (0, 1)])
    head.scheduler, head.W.scheduler = _Recorder(), _Recorder()
    manager = SchedulerManager(deep_supervision=ds)
    manager.auto_register_all()
    manager.step(epoch=0)
    assert head.scheduler.epochs == [0] and head.W.scheduler.epochs == [0]


@pytest.mark.parametrize("event", ["on_epoch_start", "on_epoch_end"])
def test_head_schedule_assigned_during_training(training, event):
    """A lazy head gets its weights in the first batch, so their scheduler can come only later."""
    trainer, layers = training
    head, schedule = layers[3], _Recorder()

    def assign(trainer, epoch, **kwargs):
        if epoch == 1:
            head.W.scheduler = schedule

    trainer.register_hook(event, assign)
    trainer.train([_batch(4)], epochs=4, train_amp=False)
    assert schedule.epochs == ([1, 2, 3] if event == "on_epoch_start" else [2, 3])


# Review F5.2a-C (D-076): schedules that no test followed through train().


@pytest.mark.parametrize("position", [2, 3, 4], ids=["model", "early", "late"])
@pytest.mark.parametrize("owner", ["layer", "W"])
def test_schedules_of_own_optimizers(training, owner, position):
    """A layer or parameter can have its own optimizer, whose schedule must also step in a head."""
    trainer, layers = training
    batch = _batch(6)
    weights = _initialized(trainer, layers, batch[0])
    layer = layers[position]
    own = SGD(0.2)
    own.scheduler = LinearWarmup(own, "learning_rate", warmup_epochs=4, total_epochs=8)
    (layer if owner == "layer" else layer.W).optimizer = own
    rates = []
    trainer.register_hook("on_batch_start", lambda trainer, **kwargs: rates.append(float(own.learning_rate)))
    trainer.train([batch], epochs=4, train_amp=False)
    assert rates == pytest.approx([0.05, 0.1, 0.15, 0.2])

    scheduled = weights[position] if owner == "layer" else weights[position][:1]
    for rate in (0.05, 0.1, 0.15, 0.2):
        # Scales are relative to the rate 0.1 of the main optimizer.
        _joint_sgd(weights[:3], weights[3:], [batch], scales=[(p, rate / 0.1) for p in scheduled])
    for layer, expected in zip(layers, weights, strict=True):
        assert_close_torch(layer.W, expected[0])
        assert_close_torch(layer.b, expected[1])


@pytest.mark.parametrize("event", ["on_train_start", "on_epoch_start", "on_epoch_end"])
@pytest.mark.parametrize("owner", ["head", "global"])
def test_loss_weight_schedule_assigned_during_training(training, tmp_path, owner, event):
    """Saving registers schedules too, so the weights must not depend on it (K-692)."""
    from lunarlearn.train.callbacks import ModelCheckpoint

    first = 1 if event == "on_epoch_end" else 0
    batch = _batch(4)
    results = []
    for saved in (False, True):
        np.random.seed(0)
        trainer, layers = _trainer()
        ds = trainer.deep_supervision
        target, attr, slot = {
            "head": (ds.classifiers[0], "weight", "scheduler"),
            "global": (ds, "global_weight", "global_scheduler"),
        }[owner]
        base = getattr(target, attr)

        def assign(trainer, epoch=0, target=target, attr=attr, slot=slot, **kwargs):
            if epoch == 0:
                setattr(target, slot, LinearWarmup(target, attr, warmup_epochs=4, total_epochs=8))

        values = []

        def record(trainer, target=target, attr=attr, values=values, **kwargs):
            values.append(float(getattr(target, attr)))

        trainer.register_hook(event, assign)
        trainer.register_hook("on_batch_start", record)
        if saved:
            trainer.callbacks.append(ModelCheckpoint(tmp_path / "run.npz", save_best_only=False))
        trainer.train([batch], epochs=4, train_amp=False)
        assert values == pytest.approx([base] * first + [base * (i + 1) / 4 for i in range(first, 4)])
        results.append([p.data.copy() for layer in layers for p in (layer.W, layer.b)])
    for plain, with_saving in zip(*results, strict=True):
        np.testing.assert_array_equal(with_saving, plain)


@pytest.mark.parametrize("as_list", [False, True])
def test_module_head_state(lunar, as_list):
    layer = Dense(3)
    layer.initialize((4,))
    aux = AuxiliaryClassifier(0, [layer] if as_list else layer, CrossEntropy())
    state = aux.state_dict()
    assert "head" in state
    np.testing.assert_equal(state["head"], aux.head.state_dict())
