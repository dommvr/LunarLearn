"""Batch access, input ownership and resuming global regularizers."""

import gc
import weakref

import numpy as np
import pytest

import lunarlearn
from lunarlearn.core import Tensor
from lunarlearn.nn import Module, Sequential
from lunarlearn.nn.layers import Activation, Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.regularizers import (
    L1,
    L2,
    BaseRegularizer,
    CompositeRegularizer,
    HessianTrace,
    InformationBottleneck,
    Jacobian,
    MaxNorm,
    SharpnessAware,
)
from lunarlearn.train.trainer import Trainer


def _batch():
    return Tensor([[1., -2.], [0.25, 0.75]]), Tensor([1, 0], dtype="int64")


def _trainer():
    net = Sequential(Dense(3, activation="tanh"), Dense(2))
    net(_batch()[0])
    return Trainer(net, SGD(0.1), CrossEntropy(eps=0))


@pytest.mark.parametrize("tracked", [False, True])
def test_jacobian_uses_one_forward_on_private_input(lunar, tracked):
    seen = []

    class Net(Module):
        def __init__(self):
            super().__init__()
            self.head = Dense(2)
            self.head.initialize((2,))

        def forward(self, x):
            seen.append(x)
            return self.head(x)

    x, y = _batch()
    x.requires_grad_(tracked)
    trainer = Trainer(Net(), SGD(0.1), CrossEntropy())
    trainer.regularization(Jacobian())
    trainer.train([(x, y)])
    forwarded, = seen
    assert forwarded.requires_grad
    assert not np.shares_memory(forwarded.data, x.data)
    np.testing.assert_array_equal(forwarded.data, x.data)
    assert x.requires_grad == tracked and x.grad is None


def test_jacobian_rejects_integer_input_before_forward(lunar):
    trainer = _trainer()
    trainer.regularization(L2() + Jacobian())
    with pytest.raises(TypeError, match="Jacobian.*int64"):
        trainer.train([(Tensor([[1, 2], [3, 4]], dtype="int64"), _batch()[1])])


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace])
@pytest.mark.parametrize("composite", [False, True])
def test_batch_penalty_as_local_regularizer_is_an_error(lunar, cls, composite):
    layer = Dense(2)
    layer.regularizer = L2() + cls() if composite else cls()
    trainer = Trainer(Sequential(layer), SGD(0.1), CrossEntropy())
    with pytest.raises(TypeError, match=cls.__name__):
        trainer.train([_batch()])


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace])
def test_batch_regularizer_resume(lunar, tmp_path, cls):
    original = _trainer()
    original.regularization(L2(0.1) + cls(0.2))
    keys = set(original.model.state_dict())
    original.train([_batch()])
    assert set(original.model.state_dict()) == keys
    assert not hasattr(original.model, "last_input")
    assert not hasattr(original.model, "last_output")
    path = tmp_path / "trainer.npz"
    lunarlearn.save(original, path)
    original.train([_batch()], epochs=3)

    resumed = _trainer()
    resumed.regularization(L2() + cls())
    resumed.load_state_dict(lunarlearn.load(path))
    assert resumed.regularizer.state_dict() == original.regularizer.state_dict()
    resumed.train([_batch()], epochs=3)
    assert resumed.trained_steps == original.trained_steps == 3
    for p, q in zip(resumed.model.parameters(), original.model.parameters(), strict=True):
        np.testing.assert_array_equal(p.data, q.data)


def test_plain_callable_receives_only_model_and_input_is_not_copied(lunar, monkeypatch):
    trainer = _trainer()
    x, y = _batch()
    seen = []
    forward = trainer.model.forward

    def record(batch):
        seen.append(batch)
        return forward(batch)

    def penalty(model):
        assert model is trainer.model
        seen.append(model)
        return L2()(model)

    monkeypatch.setattr(trainer.model, "forward", record)
    trainer.regularization(penalty)
    trainer.train([(x, y)])
    assert len(seen) == 2 and seen[0] is x and seen[1] is trainer.model


# =====================================================================
# Added by the F8.11b-C review
# =====================================================================

class _ConstantBatchPenalty(BaseRegularizer):
    """A batch penalty of 7 that makes the ordinary terms next to it visible."""

    needs_batch = True

    def batch_loss(self, model, X, y, preds, loss_fn):
        return Tensor(7.)


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace, SharpnessAware])
@pytest.mark.parametrize("place", ["layer without weights", "container", "parameter"])
def test_batch_penalty_outside_weighted_layers_is_an_error(lunar, cls, place):
    dense, activation = Dense(2), Activation("tanh")
    dense.initialize((2,))
    net = Sequential(dense, activation)
    owner = {"layer without weights": activation, "container": net, "parameter": dense.W}[place]
    owner.regularizer = cls()
    with pytest.raises(TypeError, match=cls.__name__):
        Trainer(net, SGD(0.1), CrossEntropy()).train([_batch()])


@pytest.mark.parametrize("mode", ["override", "additive"])
def test_local_penalties_count_once_next_to_a_batch_penalty(lunar, mode):
    trainer = _trainer()
    net = trainer.model
    first, second = (m for m in net.modules() if isinstance(m, Dense))
    first.regularizer = L1(0.5)
    penalty = CompositeRegularizer([L2(0.1), _ConstantBatchPenalty(), L2(0.3)], combine_mode=mode)
    # L1 of a layer includes its bias. The global (0.1 + 0.3) / 2 * ||W||² skips biases
    # and, in override mode, also the layer that has its own penalty.
    expected = 7 + 0.5 * (np.abs(first.W.data).sum() + np.abs(first.b.data).sum()) + 0.2 * (second.W.data ** 2).sum()
    if mode == "additive":
        expected += 0.2 * (first.W.data ** 2).sum()
    x, y = _batch()
    assert penalty.batch_loss(net, x, y, net(x), trainer.loss_fn).item() == pytest.approx(expected, rel=1e-12)


def test_information_bottleneck_counts_next_to_a_batch_penalty(lunar):
    trainer = _trainer()
    net = trainer.model
    net.mu, net.logvar = Tensor([1., -2.]), Tensor([0., np.log(2.)])
    # KL = 0.5 * sum(mu² + exp(logvar) - logvar - 1)
    expected = 7 + 0.1 * 0.5 * (1 + 4 + (2 - np.log(2.) - 1))
    x, y = _batch()
    penalty = InformationBottleneck(0.1) + _ConstantBatchPenalty()
    assert penalty.batch_loss(net, x, y, net(x), trainer.loss_fn).item() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace, SharpnessAware])
def test_batch_penalty_reuses_forward_and_main_loss(lunar, monkeypatch, cls):
    trainer = _trainer()
    forward, loss_fn, calls = trainer.model.forward, trainer.loss_fn, []

    def counted_forward(x):
        calls.append("forward")
        return forward(x)

    def counted_loss(preds, y):
        calls.append("loss")
        return loss_fn(preds, y)

    monkeypatch.setattr(trainer.model, "forward", counted_forward)
    monkeypatch.setattr(trainer, "loss_fn", counted_loss)
    trainer.regularization(cls())
    trainer.train([_batch(), _batch()])
    assert calls == ["forward", "loss"] * 2


def test_jacobian_rejects_integer_input_before_lazy_initialization(lunar):
    net = Sequential(Dense(2))
    trainer = Trainer(net, SGD(0.1), CrossEntropy())
    trainer.regularization(Jacobian())
    with pytest.raises(TypeError, match="Jacobian.*int64"):
        trainer.train([(Tensor([[1, 2], [3, 4]], dtype="int64"), _batch()[1])])
    assert net.parameters() == []


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace, SharpnessAware])
@pytest.mark.parametrize("fail", [None, "penalty", "on_batch_end"])
def test_batch_graph_is_released_without_gc(lunar, monkeypatch, cls, fail):
    trainer = _trainer()
    penalty = SharpnessAware(0.1, detach=False) if cls is SharpnessAware else cls(0.1)
    trainer.regularization(L2(0.1) + penalty)
    forward, batch_loss, refs = trainer.model.forward, cls.batch_loss, []

    def tracked_forward(x):
        preds = forward(x)
        refs.extend([weakref.ref(x), weakref.ref(preds)])
        return preds

    def tracked_batch_loss(self, *args):
        value = batch_loss(self, *args)
        refs.append(weakref.ref(value))
        if fail == "penalty":
            raise RuntimeError("stop")
        return value

    def stop(trainer, **logs):
        raise RuntimeError("stop")

    monkeypatch.setattr(trainer.model, "forward", tracked_forward)
    monkeypatch.setattr(cls, "batch_loss", tracked_batch_loss)
    if fail == "on_batch_end":
        trainer.register_hook("on_batch_end", stop)

    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        if fail is None:
            trainer.train([_batch(), _batch()])
        else:
            with pytest.raises(RuntimeError, match="stop") as error:
                trainer.train([_batch()])
            # The traceback holds the frames of the interrupted step.
            del error
        assert len(refs) == (6 if fail is None else 3)
        assert all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()
    assert all(p.grad is None or not p.grad.any() for p in trainer.model.parameters())


# =====================================================================
# Local penalties next to a single batch penalty (K-1035)
# =====================================================================

class _PlainBatchPenalty:
    """The documented protocol without BaseRegularizer: needs_batch and batch_loss."""

    needs_batch = True

    def batch_loss(self, model, X, y, preds, loss_fn):
        return Tensor(7.)


class _RecordingL2(L2):
    """Collect the weights whose penalty is computed."""

    def __init__(self, lam):
        super().__init__(lam)
        self.seen = []

    def loss(self, param):
        self.seen.append(param)
        return super().loss(param)


_ALONE = {
    "jacobian": lambda: Jacobian(0.2),
    "hessian": lambda: HessianTrace(0.2),
    "sharpness": lambda: SharpnessAware(0.2, detach=False),
    "own": _ConstantBatchPenalty,
    "plain": _PlainBatchPenalty,
}


@pytest.mark.xfail(strict=True, reason="K-1035")
@pytest.mark.parametrize("name", list(_ALONE))
def test_local_penalties_run_once_and_skip_frozen_layers(lunar, name):
    trainer = _trainer()
    first, second = (m for m in trainer.model.modules() if isinstance(m, Dense))
    first.regularizer, second.regularizer = _RecordingL2(0.5), _RecordingL2(0.5)
    first.frozen = True
    before = [p.data.copy() for p in (first.W, first.b)]
    trainer.regularization(_ALONE[name]())
    trainer.train([_batch(), _batch()])
    assert first.regularizer.seen == []
    assert [id(p) for p in second.regularizer.seen] == [id(second.W), id(second.b)] * 2
    for p, value in zip((first.W, first.b), before, strict=True):
        np.testing.assert_array_equal(p.data, value)


@pytest.mark.parametrize("name", [
    "jacobian", "hessian", "sharpness", "own",
    pytest.param("plain", marks=pytest.mark.xfail(strict=True, reason="K-1035")),
])
def test_layer_maxnorm_projects_once_per_step(lunar, name):
    calls = []

    class RecordingMaxNorm(MaxNorm):
        def project(self, param):
            calls.append(param)
            super().project(param)

    trainer = _trainer()
    first, second = (m for m in trainer.model.modules() if isinstance(m, Dense))
    first.regularizer = RecordingMaxNorm(0.01)
    trainer.gradient_options["accumulation_steps"] = 2
    trainer.regularization(_ALONE[name]())
    trainer.train([_batch() for _ in range(3)])
    assert trainer.trained_steps == 2
    assert [id(p) for p in calls] == [id(first.W), id(first.b)] * 2
    # One vector per output unit lies on the ball, as the unconstrained rows are longer.
    np.testing.assert_allclose(np.sqrt((first.W.data ** 2).sum(axis=1)), 0.01, rtol=1e-12)
    assert np.sqrt((second.W.data ** 2).sum(axis=1)).max() > 0.01


_SAVED_SETTINGS = {
    "jacobian": {"combine_mode": "override", "lam": 0.2},
    "hessian": {"combine_mode": "override", "lam": 0.2, "epsilon": 1e-3, "probes": 1, "with_layer": True},
    "sharpness": {"combine_mode": "override", "lam": 0.2, "with_layer": True, "detach": False},
}


@pytest.mark.parametrize("name", list(_SAVED_SETTINGS))
def test_resume_one_batch_penalty_with_local_penalties(lunar, tmp_path, name):
    def build(lam):
        trainer = _trainer()
        first, second = (m for m in trainer.model.modules() if isinstance(m, Dense))
        first.regularizer, second.W.regularizer = L2(lam), L2(2 * lam)
        penalty = _ALONE[name]()
        trainer.regularization(penalty)
        return trainer, penalty

    original, penalty = build(0.5)
    original.train([_batch()])
    # The saved entry is the penalty itself, as in files written before K-1035.
    assert original.regularizer is penalty
    assert original.state_dict()["regularizer"] == _SAVED_SETTINGS[name]
    path = tmp_path / "trainer.npz"
    lunarlearn.save(original, path)
    original.train([_batch()], epochs=3)

    resumed, penalty = build(0.1)
    penalty.lam = 0.7
    resumed.load_state_dict(lunarlearn.load(path))
    assert penalty.lam == 0.2
    resumed.train([_batch()], epochs=3)
    assert resumed.trained_steps == original.trained_steps == 3
    for p, q in zip(resumed.model.parameters(), original.model.parameters(), strict=True):
        np.testing.assert_array_equal(p.data, q.data)
