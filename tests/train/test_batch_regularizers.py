"""Batch access, input ownership and resuming global regularizers."""

import numpy as np
import pytest

import lunarlearn
from lunarlearn.core import Tensor
from lunarlearn.nn import Module, Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.regularizers import L2, HessianTrace, Jacobian
from lunarlearn.train.trainer import Trainer


def _batch():
    return Tensor([[1., -2.], [0.25, 0.75]]), Tensor([1, 0], dtype="int64")


def _trainer():
    net = Sequential(Dense(3, activation="tanh"), Dense(2))
    net(_batch()[0])
    return Trainer(net, SGD(0.1), CrossEntropy(eps=0))


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.xfail(strict=True, reason="K-1033")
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


@pytest.mark.xfail(strict=True, reason="K-1033")
def test_jacobian_rejects_integer_input_before_forward(lunar):
    trainer = _trainer()
    trainer.regularization(L2() + Jacobian())
    with pytest.raises(TypeError, match="Jacobian.*int64"):
        trainer.train([(Tensor([[1, 2], [3, 4]], dtype="int64"), _batch()[1])])


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace])
@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.xfail(strict=True, reason="K-1034")
def test_batch_penalty_as_local_regularizer_is_an_error(lunar, cls, composite):
    layer = Dense(2)
    layer.regularizer = L2() + cls() if composite else cls()
    trainer = Trainer(Sequential(layer), SGD(0.1), CrossEntropy())
    with pytest.raises(TypeError, match=cls.__name__):
        trainer.train([_batch()])


@pytest.mark.parametrize("cls", [Jacobian, HessianTrace])
@pytest.mark.xfail(strict=True, reason="K-1033")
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
