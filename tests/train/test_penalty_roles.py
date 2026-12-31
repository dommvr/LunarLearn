"""Misplaced penalties and unsupported Jacobian inputs stop Trainer.train at once.

Output penalties belong in layer.activity_regularizer. InformationBottleneck needs
latent statistics of the whole model, so it is a global penalty. Anywhere else
they would be skipped without a message, also as one term of a sum.
"""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn import Module, Sequential
from lunarlearn.nn import regularizers as reg
from lunarlearn.nn.layers import Activation, Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer

_OUTPUT_PENALTIES = {
    "Activity": reg.Activity,
    "Noise": reg.Noise,
    "FisherLogit": reg.FisherLogit,
    "Contractive": reg.Contractive,
    "ActivationHook": lambda: reg.ActivationHook(lambda A: (A ** 2).sum()),
}
_PENALTIES = {**_OUTPUT_PENALTIES, "InformationBottleneck": reg.InformationBottleneck}

# Place -> path expected in the message. The model itself has an empty path.
_PLACES = {
    "layer": "'0", "layer without weights": "'1'", "container": "'2'", "model": "model",
    "parameter": "'0.W'", "parameter of an untrainable layer": "'2.0.W'",
}
_GLOBAL = {"none": lambda: None, "L2": reg.L2, "Jacobian": reg.Jacobian}


def _batch():
    return Tensor([[1., -2.], [0.25, 0.75]]), Tensor([1, 0], dtype="int64")


def _model(activation="linear"):
    first, inner, last = Dense(3, activation=activation), Dense(3), Dense(2)
    first.initialize((2,))
    inner.initialize((3,))
    last.initialize((3,))
    return Sequential(first, Activation("tanh"), Sequential(inner), last), first, inner


def _start(net, penalty):
    """Train on one batch and return the raised error and the number of started runs."""
    trainer, started = Trainer(net, SGD(0.1), CrossEntropy()), []
    trainer.regularization(penalty)
    trainer.register_hook("on_train_start", lambda trainer, **logs: started.append(True))
    with pytest.raises(TypeError) as error:
        trainer.train([_batch()])
    assert started == [] and trainer.trained_steps == 0
    return str(error.value)


def _role_cases():
    for name in _PENALTIES:
        for place in _PLACES:
            for combined in (False, True):
                known = name != "InformationBottleneck" and not combined and place in ("layer", "parameter")
                issue = "K-1037" if name == "InformationBottleneck" else "K-1036"
                marks = () if known else pytest.mark.xfail(strict=True, reason=issue)
                yield pytest.param(name, place, combined, marks=marks,
                                   id=f"{name}-{place}-{'sum' if combined else 'alone'}")


@pytest.mark.parametrize("global_penalty", list(_GLOBAL))
@pytest.mark.parametrize("name, place, combined", list(_role_cases()))
def test_misplaced_penalty_is_an_error_before_training(lunar, name, place, combined, global_penalty):
    net, first, inner = _model()
    penalty = _PENALTIES[name]()
    if combined:
        penalty = reg.L1() + (reg.L2() + penalty)
    if place == "parameter of an untrainable layer":
        inner.trainable = False
    nested = next(m for m in net.modules() if isinstance(m, Sequential) and m is not net)
    owner = {
        "layer": first, "layer without weights": next(m for m in net.modules() if isinstance(m, Activation)),
        "container": nested, "model": net,
        "parameter": first.W, "parameter of an untrainable layer": inner.W,
    }[place]
    owner.regularizer = penalty
    message = _start(net, _GLOBAL[global_penalty]())
    assert name in message and _PLACES[place] in message
    hint = "Trainer.regularization()" if name == "InformationBottleneck" else "layer.activity_regularizer"
    assert hint in message


@pytest.mark.parametrize("name, issue", [("Activity", "K-1036"), ("InformationBottleneck", "K-1037")])
def test_misplaced_penalty_of_lazy_parameter(lunar, request, name, issue):
    request.applymarker(pytest.mark.xfail(strict=True, reason=issue))
    layer = Dense(2)
    layer.set_param("W", regularizer=reg.L2() + _PENALTIES[name]())
    message = _start(Sequential(layer), None)
    assert name in message and "'0.W'" in message


@pytest.mark.xfail(strict=True, reason="K-1036")
@pytest.mark.parametrize("covered", [False, True], ids=["used", "every weight has a local penalty"])
@pytest.mark.parametrize("combined", [False, True], ids=["alone", "sum"])
@pytest.mark.parametrize("name", list(_OUTPUT_PENALTIES))
def test_global_output_penalty_is_an_error_before_training(lunar, name, combined, covered):
    net, *_ = _model()
    if covered:
        for layer in net.modules():
            if isinstance(layer, Dense):
                layer.regularizer = reg.L2()
    penalty = _PENALTIES[name]()
    message = _start(net, reg.L2() + penalty if combined else penalty)
    assert name in message and "layer.activity_regularizer" in message


@pytest.mark.parametrize("name", list(_OUTPUT_PENALTIES))
def test_activity_regularizer_keeps_working(lunar, name):
    net, first, _ = _model("sigmoid")  # FisherLogit needs probabilities.
    twin, *_ = _model("sigmoid")
    twin.load_state_dict(net.state_dict())
    first.activity_regularizer = _PENALTIES[name]()
    for model in (net, twin):
        Trainer(model, SGD(0.1), CrossEntropy()).train([_batch()])
    assert any((p.data != q.data).any() for p, q in zip(net.parameters(), twin.parameters(), strict=True))


# =====================================================================
# InformationBottleneck as a global penalty
# =====================================================================

class _Latent(Module):
    def __init__(self):
        super().__init__()
        self.mean = Dense(2, bias=False)
        self.mean.initialize((2,))
        self.head = Dense(2)
        self.head.initialize((2,))

    def forward(self, x):
        self.mu = self.mean(x)
        self.logvar = Tensor([0., 0.])
        return self.head(self.mu.detach())


@pytest.mark.parametrize("combined", [False, True], ids=["alone", "sum"])
def test_global_information_bottleneck_still_trains(lunar, combined):
    net = _Latent()
    x, y = _batch()
    weight = net.mean.W.data.copy()
    trainer = Trainer(net, SGD(0.1), CrossEntropy())
    trainer.regularization(reg.L2(0.0) + reg.InformationBottleneck(0.5) if combined else reg.InformationBottleneck(0.5))
    trainer.train([(x, y)])
    # KL = 0.5 * sum(mu²) + const with mu = x W^T, so d(0.5 * KL)/dW = 0.5 * mu^T x.
    grad = 0.5 * (x.data @ weight.T).T @ x.data
    np.testing.assert_allclose(net.mean.W.data, weight - 0.1 * grad, rtol=1e-12)


# =====================================================================
# The input of penalties that differentiate with respect to X
# =====================================================================

class _TwoInputs(Module):
    """Accept a tuple, a list or a dict of two equal inputs, and count forward passes."""

    def __init__(self, lazy=False):
        super().__init__()
        self.head = Dense(2)
        if not lazy:
            self.head.initialize((2,))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if isinstance(x, dict):
            x = tuple(x.values())
        return self.head(x[0] + x[1])


class _OwnTracked(reg.BaseRegularizer):
    needs_batch = True
    needs_input_grad = True

    def batch_loss(self, model, X, y, preds, loss_fn):
        return Tensor(0.)


_INPUTS = {
    "tuple": lambda x: (x, x),
    "list": lambda x: [x, x],
    "dict": lambda x: {"left": x, "right": x},
}


@pytest.mark.xfail(strict=True, reason="K-1037")
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("build, name", [
    (reg.Jacobian, "Jacobian"),
    (lambda: reg.HessianTrace() + reg.Jacobian(), "Jacobian"),
    (_OwnTracked, "_OwnTracked"),
], ids=["alone", "sum", "own"])
@pytest.mark.parametrize("kind", list(_INPUTS))
def test_input_penalty_rejects_several_inputs(lunar, kind, build, name, lazy):
    net = _TwoInputs(lazy)
    x, y = _batch()
    trainer = Trainer(net, SGD(0.1), CrossEntropy())
    trainer.regularization(build())
    with pytest.raises(TypeError, match=rf"{name}.*one Tensor.*{kind}"):
        trainer.train([(_INPUTS[kind](x), y)])
    assert net.calls == 0
    assert len(net.parameters()) == (0 if lazy else 2)


@pytest.mark.parametrize("kind", list(_INPUTS))
@pytest.mark.parametrize("build", [lambda: None, reg.L2, reg.HessianTrace, lambda: reg.SharpnessAware(detach=False)],
                         ids=["none", "L2", "HessianTrace", "SharpnessAware"])
def test_other_penalties_accept_several_inputs(lunar, kind, build):
    net = _TwoInputs()
    x, y = _batch()
    trainer = Trainer(net, SGD(0.1), CrossEntropy())
    trainer.regularization(build())
    trainer.train([(_INPUTS[kind](x), y)])
    assert net.calls == trainer.trained_steps == 1


def test_jacobian_accepts_an_array(lunar):
    net, *_ = _model()
    twin, *_ = _model()
    twin.load_state_dict(net.state_dict())
    x, y = _batch()
    for model, inputs in ((net, x.data), (twin, x)):
        trainer = Trainer(model, SGD(0.1), CrossEntropy())
        trainer.regularization(reg.Jacobian(0.2))
        trainer.train([(inputs, y)])
    for p, q in zip(net.parameters(), twin.parameters(), strict=True):
        np.testing.assert_array_equal(p.data, q.data)
