"""Epoch policies and parameter-local optimizer state against PyTorch CPU."""

import numpy as np
import pytest
import torch

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm, Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import SGD, Adam, AdamW, SGDMomentum
from lunarlearn.train.callbacks import Callback
from lunarlearn.train.freezemanager import FreezeManager
from lunarlearn.train.trainer import Trainer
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
    pytest.param({"freeze_until": 2}, False, [True, True, False, False],
                 marks=pytest.mark.xfail(strict=True, reason="K-590")),
    pytest.param({"freeze_until": 0}, True, [False] * 4,
                 marks=pytest.mark.xfail(strict=True, reason="K-590")),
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


@pytest.mark.xfail(strict=True, reason="K-591")
def test_freeze_preserves_tracking():
    model = _Model()
    model.body.b.requires_grad = False
    manager = FreezeManager(model)
    manager.add("body", freeze_until=1, unfreeze_at=1)
    for epoch in (0, 1):
        manager.step(epoch)
        assert model.body.W.requires_grad
        assert not model.body.b.requires_grad


@pytest.mark.xfail(strict=True, reason="K-591")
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


@pytest.mark.xfail(strict=True, reason="K-590")
def test_manager_is_callback():
    assert issubclass(FreezeManager, Callback)


@pytest.mark.xfail(strict=True, reason="K-590")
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


@pytest.mark.xfail(strict=True, reason="K-632")
@pytest.mark.parametrize("target", ["0", "0.W"])
def test_sequential_names(target):
    model = Sequential(_Model().body)
    manager = FreezeManager(model)
    manager.add(target, freeze_from=0)
    manager.step(0)
    params = dict(model.named_parameters())
    assert params["0.W"].frozen
    assert params["0.b"].frozen is (target == "0")


@pytest.mark.xfail(strict=True, reason="K-632")
def test_unknown_name_lists_available_targets():
    model = _Model()
    manager = FreezeManager(model)
    with pytest.raises(KeyError) as error:
        manager.add("missing", freeze_from=0)
        manager.step(0)
    for name, _ in [*model.named_modules(), *model.named_parameters()]:
        if name:
            assert name in str(error.value)


@pytest.mark.xfail(strict=True, reason="K-590")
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
    False, pytest.param(True, marks=pytest.mark.xfail(strict=True, reason="K-590")),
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
@pytest.mark.xfail(strict=True, reason="K-590")
def test_resume_at_thaw_without_callback_state(tmp_path):
    uninterrupted = _train(AdamW, [True, True, False, False], callback=True)
    resumed = _train(AdamW, [True, True, False, False], callback=True, checkpoint=tmp_path / "state.npz")
    for name in uninterrupted:
        np.testing.assert_array_equal(resumed[name], uninterrupted[name])
