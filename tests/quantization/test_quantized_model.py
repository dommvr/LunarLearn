from contextlib import nullcontext

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.optim.optimizers.sgd import SGD
from lunarlearn.quantization.quantized_model import QuantizedModel

from .helpers import WEIGHTS, Linear, nf4_reference


def test_construct(lunar):
    model = Linear()
    wrapped = QuantizedModel(model)
    assert list(wrapped.parameters()) == [model.weight]


def test_disabled(device):
    wrapped = QuantizedModel(Linear(), quantize=False)
    y = wrapped(Tensor(np.eye(2)))
    assert y.device == device
    np.testing.assert_array_equal(y.numpy(), WEIGHTS)


def test_forward(device):
    x = np.array([[1., 2.], [-1., 3.], [0., 1.]])
    wrapped = QuantizedModel(Linear(), block_size=2)
    y = wrapped(Tensor(x))
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), x @ nf4_reference(WEIGHTS, 2)[1], rtol=1e-6)


def test_load_after_forward(device):
    source = QuantizedModel(Linear(), block_size=2)
    target = QuantizedModel(Linear(-WEIGHTS), block_size=2)
    x = Tensor(np.eye(2))
    target(x)
    target.load_state_dict(source.state_dict())
    np.testing.assert_allclose(target(x).numpy(), nf4_reference(WEIGHTS, 2)[1], rtol=1e-6)


def test_sgd_updates_master_and_next_forward(device):
    model = Linear()
    wrapped = QuantizedModel(model, block_size=2)
    x = Tensor(np.eye(2))
    y = wrapped(x)
    np.testing.assert_allclose(y.numpy(), nf4_reference(WEIGHTS, 2)[1], rtol=1e-6)
    y.sum().backward()
    SGD(learning_rate=.25).step(wrapped.parameters())
    # d(sum(I @ W))/dW is one at every entry.
    updated = WEIGHTS - .25
    np.testing.assert_allclose(model.weight.master.numpy(), updated)
    np.testing.assert_allclose(wrapped(x).numpy(), nf4_reference(updated, 2)[1], rtol=1e-6)


@pytest.mark.parametrize("mode", ["no_grad", "frozen"])
def test_constant_weights_are_quantized(device, mode):
    model = Linear()
    model.weight.frozen = mode == "frozen"
    wrapped = QuantizedModel(model, block_size=4)
    with backend.no_grad() if mode == "no_grad" else nullcontext():
        y = wrapped(Tensor(np.eye(2)))
    np.testing.assert_allclose(y.numpy(), nf4_reference(WEIGHTS, 4)[1], rtol=1e-6)
