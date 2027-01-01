import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.quantization.quantization import quantization_autocast

from .helpers import WEIGHTS, Linear, nf4_reference


def test_disabled_context(device):
    model = Linear()
    with quantization_autocast(enabled=False):
        np.testing.assert_array_equal(model(Tensor(np.eye(2))).numpy(), WEIGHTS)


def test_autocast_scope(device):
    model = Linear()
    x = Tensor(np.eye(2))
    with pytest.raises(RuntimeError, match="leave scope"):
        with quantization_autocast(bits=4, block_size=2):
            y = model(x)
            assert y.device == device
            np.testing.assert_allclose(y.numpy(), nf4_reference(WEIGHTS, 2)[1], rtol=1e-6)
            raise RuntimeError("leave scope")
    np.testing.assert_array_equal(model(x).numpy(), WEIGHTS)


def test_nested_scopes(device):
    weight = Linear().weight

    def check(block_size):
        expected = WEIGHTS if block_size is None else nf4_reference(WEIGHTS, block_size)[1]
        np.testing.assert_allclose(weight.to_compute().numpy(), expected, rtol=1e-6)

    with quantization_autocast(block_size=4):
        check(4)
        with quantization_autocast(block_size=1):
            check(1)
        check(4)
        with quantization_autocast(enabled=False):
            check(None)
        check(4)
    check(None)


def test_activation_hook_sees_only_layer_operation(lunar):
    model = Linear()
    names = []
    model.weight.register_activation_hook(lambda out: names.append(out.grad_fn))
    x = Tensor(np.eye(2))
    model(x)
    plain = names.copy()
    names.clear()
    with quantization_autocast():
        model(x)
    assert len(plain) == 1
    assert names == plain


def test_unsupported_bits(lunar):
    with pytest.raises(ValueError, match="bits=4"):
        with quantization_autocast(bits=8):
            pass
