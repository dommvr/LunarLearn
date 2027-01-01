"""Epoch policies and parameter-local optimizer state against PyTorch CPU."""

import numpy as np
import pytest
import torch

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import ModuleList, Sequential
from lunarlearn.nn.layers import BatchNorm, Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.module import Module
from lunarlearn.nn.normalization.weightnorm import WeightNorm
from lunarlearn.nn.optim.optimizers import SGD, Adam, AdamW, SGDMomentum
from lunarlearn.train.callbacks import Callback
from lunarlearn.train.freezemanager import FreezeManager
from lunarlearn.train.trainer import Trainer
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


class _Model(Module):
    def __init__(self):
        super().__init__()
        self.body = Dense(3)
        self.head = Dense(2)
        self.body.initialize((2,))
        self.head.initialize((3,))

    def forward(self, x):
        return self.head(self.body(x))


@pytest.mark.parametrize("policy,initial,expected", [
    pytest.param({"freeze_until": 2}, False, [True, True, False, False]),
    pytest.param({"freeze_until": 0}, True, [False] * 4),
    ({"unfreeze_at": 2}, True, [True, True, False, False]),
    ({"freeze_from": 2}, False, [False, False, True, True]),
])
def test_policy_boundaries(policy, initial, expected):
    model = _Model()
    if initial:
        model.body.freeze()
    manager = FreezeManager(model)
    manager.add("body", **policy)
    for epoch, frozen in enumerate(expected):
        manager.step(epoch=epoch)
        assert all(p.frozen is frozen for p in model.body.parameters())
        assert not any(p.frozen for p in model.head.parameters())


def test_freeze_preserves_tracking():
    model = _Model()
    model.body.b.requires_grad = False
    manager = FreezeManager(model)
    manager.add("body", freeze_until=1, unfreeze_at=1)
    for epoch in (0, 1):
        manager.step(epoch)
        assert model.body.W.requires_grad
        assert not model.body.b.requires_grad


def test_first_update_excludes_frozen_gradients():
    model = _Model()
    manager = FreezeManager(model)
    # Explicit thaw isolates stale gradients even if freeze_until never releases.
    manager.add("body", freeze_until=2, unfreeze_at=2)
    optimizer = SGD(learning_rate=0.1)
    initial = model.body.b.data.copy()
    for epoch, scale in enumerate((2.0, 3.0, 1.0)):
        manager.step(epoch)
        (model.body.b.to_compute().sum() * scale).backward()
        optimizer.step(model.parameters())
        optimizer.zero_grad(model.parameters())
    np.testing.assert_allclose(model.body.b.data, initial - 0.1)


def test_manager_is_callback():
    assert issubclass(FreezeManager, Callback)


@pytest.mark.parametrize("clear", ["module", "optimizer"])
@pytest.mark.parametrize("policy", ["method", "manager"])
def test_thaw_after_existing_frozen_gradient(ops_backend, clear, policy):
    layer = Dense(1, bias=False)
    layer.initialize((2,))
    p = layer.W
    ref = to_torch(p.data).requires_grad_(False)
    optimizer = SGD(learning_rate=0.25)
    if policy == "method":
        layer.freeze()
    else:
        manager = FreezeManager(layer)
        manager.add("W", freeze_until=1)
        manager.step(0)
    assert p.frozen and p.requires_grad
    # Explicit master access can still produce gradients during the frozen period.
    (p.master * 7).sum().backward()
    optimizer.step(layer.parameters())
    assert_close_torch(p.data, ref)
    assert_close_torch(p.grad, torch.full_like(ref, 7))
    if clear == "module":
        layer.zero_grad()
    else:
        optimizer.zero_grad(layer.parameters(with_layer=True))
    assert p.grad is None
    if policy == "method":
        layer.unfreeze()
    else:
        manager.step(1)
    assert not p.frozen and p.requires_grad
    ref.requires_grad_(True)
    x = Tensor([[2., -3.]])
    layer(x).sum().backward()
    (to_torch(x) @ ref.T).sum().backward()
    optimizer.step(layer.parameters())
    torch.optim.SGD([ref], lr=0.25).step()
    assert_close_torch(p.data, ref)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("mode", ["plain", "amp"])
def test_random_freeze_sequence(ops_backend, monkeypatch, mode, seed):
    # torch counts Adam steps per parameter, so a thawed weight continues from its own moments.
    from lunarlearn.core.tensor import checkpoint

    if mode == "amp":
        # Compute in float32 to compare casts and loss scaling without float16 rounding.
        backend.set_mixed_precision(True)
        monkeypatch.setattr(amp._AmpState, "available", True)
    rng = np.random.default_rng(seed)
    first, second = Dense(4, activation="tanh"), Dense(2)
    model = Sequential(first, second)
    model(Tensor(np.zeros((1, 3))))
    layers = {"first": first, "second": second}
    params = [(layer, name, getattr(layers[layer], name)) for layer in layers for name in ("W", "b")]
    refs = [to_torch(p.data, requires_grad=True) for _, _, p in params]
    optimizer, torch_optimizer = Adam(learning_rate=0.05), torch.optim.Adam(refs, lr=0.05)
    for epoch in range(8):
        frozen, target = bool(rng.integers(2)), list(layers)[rng.integers(2)]
        kind = ("module", "manager", "parameter")[rng.integers(3)]
        if kind == "module":
            layers[target].freeze() if frozen else layers[target].unfreeze()
        elif kind == "manager":
            manager = FreezeManager(layers[target])
            manager.add("", **{"freeze_from" if frozen else "unfreeze_at": epoch})
            manager.step(epoch)
        else:
            layers[target].b.frozen = frozen
        for (layer, name, _), ref in zip(params, refs, strict=True):
            if layer == target and (kind != "parameter" or name == "b"):
                ref.requires_grad_(not frozen)

        x = rng.standard_normal((5, 3))
        model.zero_grad()
        torch_optimizer.zero_grad()
        with amp.autocast(enabled=mode == "amp", dtype=np.float32 if mode == "amp" else None):
            hidden = checkpoint(first, Tensor(x)) if rng.integers(2) else first(Tensor(x))
            loss = (second(hidden) ** 2).mean()
        w, b, v, c = refs
        expected = ((torch.tanh(to_torch(x) @ w.T + b) @ v.T + c) ** 2).mean()
        amp.scale_loss(loss).backward()
        if expected.requires_grad:
            expected.backward()
        for (*_, p), ref in zip(params, refs, strict=True):
            assert p.requires_grad and p.frozen is not ref.requires_grad
            assert (p.grad is None) == (ref.grad is None)
        amp.step_if_ready(optimizer, model)
        amp.update_scale()
        torch_optimizer.step()
        tolerance = dict(rtol=1e-4, atol=1e-5) if mode == "amp" else {}
        for (*_, p), ref in zip(params, refs, strict=True):
            assert_close_torch(p.data, ref.detach(), **tolerance)


def test_two_policies_by_name():
    model = _Model()
    manager = FreezeManager(model)
    manager.add("body", freeze_from=2)
    manager.add("head.b", freeze_until=1)
    for epoch in range(4):
        manager.step(epoch)
        assert model.body.W.frozen is model.body.b.frozen is (epoch >= 2)
        assert model.head.b.frozen is (epoch < 1)
        assert not model.head.W.frozen


def test_random_policies_follow_registration_order():
    # Independent reading of D-126. Each policy may change the flags of its
    # parameters, later policies win, and untouched flags carry over.
    names = ["body.W", "body.b", "head.W", "head.b"]
    targets = ["", "body", "head", *names]
    kinds = ["freeze_until", "unfreeze_at", "freeze_from"]
    rng = np.random.default_rng(126)
    for _ in range(40):
        model = _Model()
        params = dict(model.named_parameters())
        manager = FreezeManager(model)
        policies = [(targets[rng.integers(7)], kinds[rng.integers(3)], int(rng.integers(5)))
                    for _ in range(rng.integers(1, 5))]
        for target, kind, k in policies:
            manager.add(target, **{kind: k})
        expected = dict.fromkeys(names, False)
        for epoch in range(5):
            for target, kind, k in policies:
                if kind == "freeze_until":
                    state = epoch < k
                elif epoch >= k:
                    state = kind == "freeze_from"
                else:
                    continue
                for name in names:
                    if target in ("", name) or name.startswith(target + "."):
                        expected[name] = state
            manager.step(epoch)
            assert {n: p.frozen for n, p in params.items()} == expected, (policies, epoch)


def test_freeze_until_then_freeze_from_in_one_policy():
    model = _Model()
    manager = FreezeManager(model)
    manager.add("body", freeze_until=2, freeze_from=4)
    for epoch, frozen in enumerate([True, True, False, False, True, True]):
        manager.step(epoch)
        assert all(p.frozen is frozen for p in model.body.parameters())


@pytest.mark.parametrize("target", ["0", "0.W"])
def test_sequential_names(target):
    model = Sequential(_Model().body)
    manager = FreezeManager(model)
    manager.add(target, freeze_from=0)
    manager.step(0)
    params = dict(model.named_parameters())
    assert params["0.W"].frozen
    assert params["0.b"].frozen is (target == "0")


def _nested_model():
    def dense(nodes, inputs):
        layer = Dense(nodes)
        layer.initialize((inputs,))
        return layer

    first = dense(3, 2)
    WeightNorm(first.W)
    inner = Module()
    inner.seq = Sequential(dense(2, 3), dense(2, 2))
    inner.extra = Parameter([1.0, 2.0])
    inner.blocks = ModuleList([dense(2, 2), Sequential(dense(2, 2))])
    model = Sequential(first, ModuleList([dense(3, 3), dense(3, 3)]), inner)
    model.head = dense(1, 2)
    return model


def test_every_named_target_freezes_its_subtree():
    # K-632: paths come from the model's own listings, including the empty
    # root path, container indices and the WeightNorm scale under its weight.
    model = _nested_model()
    params = dict(model.named_parameters())
    names = [name for name, _ in model.named_modules()] + list(params)
    assert {"", "1.0", "2.blocks.1.0", "0.W.norm.g", "2.extra"} <= set(names)
    for name in names:
        expected = {n for n in params if name == "" or n == name or n.startswith(name + ".")}
        for p in params.values():
            p.frozen = False
        manager = FreezeManager(model)
        manager.add(name, freeze_until=1)
        manager.step(0)
        assert {n for n, p in params.items() if p.frozen} == expected, name
        manager.step(1)
        assert not any(p.frozen for p in params.values()), name


def test_unknown_name_lists_available_targets():
    model = _Model()
    manager = FreezeManager(model)
    with pytest.raises(KeyError) as error:
        manager.add("missing", freeze_from=0)
        manager.step(0)
    for name, _ in [*model.named_modules(), *model.named_parameters()]:
        if name:
            assert name in str(error.value)


def test_step_requires_epoch():
    with pytest.raises(TypeError):
        FreezeManager(_Model()).step()


def test_frozen_batchnorm_updates_statistics():
    model = Module()
    bn = model.norm = BatchNorm(0)
    bn.initialize((2,))
    model.train()
    manager = FreezeManager(model)
    manager.add("norm", freeze_from=0)
    manager.step(0)
    assert bn.W.frozen and bn.b.frozen
    x = Tensor([[1.0, -3.0], [3.0, 2.0], [5.0, 4.0]], requires_grad=True)
    ref = torch.nn.BatchNorm1d(2).double().requires_grad_(False)
    expected = ref(to_torch(x))
    output = bn(x)
    assert_close_torch(output, expected)
    (output * x).sum().backward()
    AdamW(learning_rate=0.1, weight_decay=0.3).step(model.parameters())
    assert_close_torch(bn.running_mean, ref.running_mean[None])
    assert_close_torch(bn.running_var, ref.running_var[None])
    assert_close_torch(bn.W.data, ref.weight[None], rtol=0, atol=0)
    assert_close_torch(bn.b.data, ref.bias[None], rtol=0, atol=0)


_OPTIMIZERS = [SGD, SGDMomentum, Adam, AdamW]


def _trainer(cls):
    options = {"weight_decay": 0.3} if cls is AdamW else {}
    return Trainer(_Model(), cls(learning_rate=0.03, **options), CrossEntropy())


def _reference(cls, params):
    if cls is SGDMomentum:
        # LunarLearn averages gradients, so v = (1 - beta) * torch_buffer.
        return torch.optim.SGD(params, lr=0.03 * (1 - 0.9), momentum=0.9)
    if cls is AdamW:
        return torch.optim.AdamW(params, lr=0.03, weight_decay=0.3)
    return (torch.optim.Adam if cls is Adam else torch.optim.SGD)(params, lr=0.03)


def _check_step(trainer, reference, weights):
    optimizer = trainer.optimizer
    for name, p in trainer.model.named_parameters():
        ref = weights[name]
        assert_close_torch(p.data, ref)
        assert backend.device_of(p.data) == backend.get_device()
        state = getattr(optimizer, "state", {}).get(p)
        expected = reference.state.get(ref)
        for value in (state or {}).values():
            if backend.is_array(value):
                assert backend.device_of(value) == backend.get_device()
        if expected is None:
            assert state is None
        elif isinstance(optimizer, SGDMomentum):
            assert_close_torch(state["v"], 0.1 * expected["momentum_buffer"])
        else:
            assert state["step"] == expected["step"].item()
            assert_close_torch(state["m"], expected["exp_avg"])
            assert_close_torch(state["v"], expected["exp_avg_sq"])


class _Observe(Callback):
    def __init__(self, schedule):
        self.schedule = schedule
        self.epochs = []

    def on_epoch_start(self, trainer, epoch, **logs):
        self.epochs.append(epoch)
        for p in trainer.model.body.parameters():
            assert p.frozen is self.schedule[epoch]
            assert p.requires_grad and p.master.requires_grad


def _train(cls, schedule, *, callback=False, checkpoint=None):
    backend.set_seed(42)
    x = np.array([[1, -2], [0.5, 1], [-1, 0.3], [2, 1]], dtype=backend.DTYPE)
    y = np.array([0, 1, 1, 0])
    loader = DataLoader(ArrayDataset(x, y), batch_size=2, shuffle=False)
    trainer = _trainer(cls)
    weights = {n: to_torch(p.data, requires_grad=True) for n, p in trainer.model.named_parameters()}
    reference = _reference(cls, list(weights.values()))
    observer = _Observe(schedule)

    def set_frozen(trainer, epoch, **logs):
        body = trainer.model.body
        if schedule[epoch]:
            body.freeze()
        else:
            body.unfreeze()

    def compare(trainer, epoch, batch, **logs):
        reference.zero_grad(set_to_none=True)
        for name in ("body.W", "body.b"):
            weights[name].requires_grad_(not schedule[epoch])
        rows = slice(2 * batch, 2 * batch + 2)
        hidden = to_torch(x[rows]) @ weights["body.W"].T + weights["body.b"]
        logits = hidden @ weights["head.W"].T + weights["head.b"]
        torch.nn.functional.cross_entropy(logits, to_torch(y[rows]).long()).backward()
        reference.step()
        _check_step(trainer, reference, weights)

    def run(trainer, epochs):
        if callback:
            manager = FreezeManager(trainer.model)
            manager.add("body", freeze_until=2)
            trainer.register_callbacks([manager, observer])
        else:
            trainer.register_hook("on_epoch_start", set_frozen)
            trainer.register_callbacks([observer])
        trainer.register_hook("on_batch_end", compare)
        trainer.train(loader, epochs=epochs, train_amp=False)

    if checkpoint is not None:
        run(trainer, 2)
        lunarlearn.save(trainer.state_dict(), checkpoint)
        trainer = _trainer(cls)
        trainer.load_state_dict(lunarlearn.load(checkpoint))
    run(trainer, 4)
    assert observer.epochs == list(range(4))
    assert trainer.trained_steps == 8
    _check_step(trainer, reference, weights)
    return {n: p.data.copy() for n, p in trainer.model.named_parameters()}


@pytest.mark.parametrize("cls", _OPTIMIZERS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
# Missing callback methods (K-590) mask changes to requires_grad (K-591).
@pytest.mark.parametrize("callback", [
    False, pytest.param(True),
])
def test_thaw_matches_torch(cls, device, callback):
    if device == "gpu":
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    _train(cls, [True, True, False, False], callback=callback)


@pytest.mark.parametrize("cls", [SGDMomentum, Adam, AdamW])
def test_existing_moments_pause(cls):
    _train(cls, [False, True, True, False])


# K-591 is also hidden until the manager supports callbacks.
def test_resume_at_thaw_without_callback_state(tmp_path):
    uninterrupted = _train(AdamW, [True, True, False, False], callback=True)
    resumed = _train(AdamW, [True, True, False, False], callback=True, checkpoint=tmp_path / "state.npz")
    for name in uninterrupted:
        np.testing.assert_array_equal(resumed[name], uninterrupted[name])


class _LazyModel(Module):
    def __init__(self):
        super().__init__()
        self.body = Dense(3)
        self.head = Dense(2)
        self.calls = []

    def forward(self, x):
        self.calls.append((self.training, backend.is_grad_enabled()))
        return self.head(self.body(x))


def _loader(shuffle=True):
    x = np.array([[1, -2], [0.5, 1], [-1, 0.3], [2, 1]], dtype=np.float64)
    return DataLoader(ArrayDataset(x, np.array([0, 1, 1, 0])), batch_size=2, shuffle=shuffle)


@pytest.mark.parametrize("cls", [SGD, AdamW])
@pytest.mark.parametrize("target", ["body", "body.W"])
def test_lazy_thaw_matches_torch(cls, target):
    model = _LazyModel()
    options = {"weight_decay": 0.3} if cls is AdamW else {}
    trainer = Trainer(model, cls(learning_rate=0.03, **options), CrossEntropy())
    manager = FreezeManager(model)
    manager.add(target, freeze_until=2)
    weights = {}
    reference = None
    epochs = []

    def snapshot(trainer, **logs):
        nonlocal reference
        weights.update({n: to_torch(p.data, requires_grad=True) for n, p in model.named_parameters()})
        assert set(weights) == {"body.W", "body.b", "head.W", "head.b"}
        reference = _reference(cls, list(weights.values()))

    def predict_step(trainer, epoch, X, y, **logs):
        epochs.append(epoch)
        reference.zero_grad(set_to_none=True)
        for name, p in model.named_parameters():
            frozen = epoch < 2 and (name == target or name.startswith(target + "."))
            assert p.frozen is frozen
            weights[name].requires_grad_(not frozen)
        hidden = to_torch(X) @ weights["body.W"].T + weights["body.b"]
        logits = hidden @ weights["head.W"].T + weights["head.b"]
        torch.nn.functional.cross_entropy(logits, to_torch(y).long()).backward()
        reference.step()

    def compare(trainer, **logs):
        _check_step(trainer, reference, weights)

    trainer.register_callbacks([manager])
    trainer.register_hook("on_train_start", snapshot)
    trainer.register_hook("on_batch_start", predict_step)
    trainer.register_hook("on_batch_end", compare)
    trainer.train(_loader(), epochs=4, train_amp=False)
    assert epochs == [0, 0, 1, 1, 2, 2, 3, 3]


def test_preview_preserves_shuffle():
    def order(initialized):
        model = _LazyModel()
        if initialized:
            model.body.initialize((2,))
            model.head.initialize((3,))
        trainer = Trainer(model, SGD(), CrossEntropy())
        batches = []
        trainer.register_hook("on_batch_start", lambda trainer, X, **kw: batches.append(X.data.copy()))
        backend.set_seed(134)
        trainer.train(_loader(), epochs=3, train_amp=False)
        return batches

    np.testing.assert_array_equal(order(False), order(True))


def test_preview_eval_and_modes(monkeypatch):
    from lunarlearn.nn.layers import Dropout

    model = _LazyModel()
    bn = BatchNorm(0)
    dropout = Dropout(keep_prob=0.5)
    model.body = Sequential(bn, dropout, Dense(3))
    trainer = Trainer(model, SGD(), CrossEntropy())
    draws = []
    rand = np.random.rand

    def draw(*shape):
        draws.append(shape)
        return rand(*shape)

    def check(trainer, **logs):
        assert model.calls == [(False, False)]
        assert all(m.training for m in model.modules())
        np.testing.assert_array_equal(bn.running_mean, 0)
        np.testing.assert_array_equal(bn.running_var, 1)
        assert not draws

    monkeypatch.setattr(np.random, "rand", draw)
    trainer.register_hook("on_train_start", check)
    trainer.train(_loader(False), train_amp=False)
    assert model.calls[1:] == [(True, True)] * 2
    assert draws


def test_initialized_resume_skips_preview(tmp_path):
    def run(resume):
        model = _LazyModel()
        model.body.initialize((2,))
        model.head.initialize((3,))
        trainer = Trainer(model, AdamW(), CrossEntropy())
        manager = FreezeManager(model)
        manager.add("body.W", freeze_until=2)
        trainer.register_callbacks([manager])
        if resume:
            trainer.load_state_dict(lunarlearn.load(tmp_path / "thaw.npz"))
        else:
            backend.set_seed(134)

            def save(trainer, epoch, **logs):
                if trainer.trained_epochs == 2:
                    lunarlearn.save(trainer.state_dict(), tmp_path / "thaw.npz")

            trainer.register_hook("on_epoch_end", save)
        model.calls.clear()  # The checkpoint also restores the recorded calls.
        trainer.train(_loader(), epochs=4, train_amp=False)
        assert model.calls == [(True, True)] * (4 if resume else 8)
        return {n: p.data.copy() for n, p in model.named_parameters()}

    continuous = run(False)
    resumed = run(True)
    for name in continuous:
        np.testing.assert_array_equal(resumed[name], continuous[name])


def test_one_shot_loader_keeps_first_batch():
    model = _LazyModel()
    trainer = Trainer(model, SGD(), CrossEntropy())
    trainer.train(iter(_loader()), train_amp=False)
    assert trainer.trained_steps == 2
    assert model.calls == [(True, True)] * 2


@pytest.mark.parametrize("freeze", ["manager", "method", "layer_flag"])
def test_clip_frozen_body_matches_torch(freeze):
    model = _Model()
    trainer = Trainer(model, SGD(learning_rate=0.5), CrossEntropy())
    trainer.gradient_options["clip_norm"] = 0.05
    if freeze == "manager":
        manager = FreezeManager(model)
        manager.add("body", freeze_from=0)
        trainer.register_callbacks([manager])
    elif freeze == "method":
        model.body.freeze()
    else:
        model.body.frozen = True

    weights = {n: to_torch(p.data, requires_grad=not n.startswith("body.")) for n, p in model.named_parameters()}
    reference = torch.optim.SGD(weights.values(), lr=0.5)
    loader = _loader(False)
    for x, y in loader:
        reference.zero_grad()
        hidden = to_torch(x) @ weights["body.W"].T + weights["body.b"]
        logits = hidden @ weights["head.W"].T + weights["head.b"]
        torch.nn.functional.cross_entropy(logits, to_torch(y).long()).backward()
        torch.nn.utils.clip_grad_norm_(weights.values(), 0.05)
        reference.step()
    trainer.train(loader, train_amp=False)
    _check_step(trainer, reference, weights)


def _boundary_cases():
    from itertools import product

    for until, thaw, start in product([None, *range(5)], repeat=3):
        if until is thaw is start is None:
            continue
        conflict = (until is not None and (
            (thaw is not None and thaw < until) or (start is not None and start <= until)
        )) or (start is not None and start == thaw)
        yield pytest.param(until, thaw, start, conflict)


@pytest.mark.parametrize("until,thaw,start,conflict", list(_boundary_cases()))
def test_combined_boundaries(until, thaw, start, conflict):
    model = _Model()
    manager = FreezeManager(model)
    if conflict:
        with pytest.raises(ValueError):
            manager.add("body.W", until, thaw, start)
        return
    manager.add("body.W", until, thaw, start)
    # Replay events in time order, testing both possible incoming states.
    for initial in (False, True):
        for epoch in range(7):
            model.body.W.frozen = initial
            expected = initial if until is None else True
            for k in range(epoch + 1):
                if k in (until, thaw):
                    expected = False
                if k == start:
                    expected = True
            manager.step(epoch)
            assert model.body.W.frozen is expected


def test_empty_policy():
    with pytest.raises(ValueError):
        FreezeManager(_Model()).add("body")


@pytest.mark.parametrize("key", ["freeze_until", "unfreeze_at", "freeze_from"])
@pytest.mark.parametrize("value,error", [(-1, ValueError), (0.5, TypeError), (True, TypeError), ("1", TypeError)])
def test_invalid_epoch(key, value, error):
    with pytest.raises(error):
        FreezeManager(_Model()).add("body", **{key: value})


def test_numpy_epoch():
    model = _Model()
    manager = FreezeManager(model)
    manager.add("body", freeze_from=np.int64(1))
    manager.step(1)
    assert model.body.W.frozen
