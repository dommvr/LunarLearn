import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.quantization.quantization import quantization_autocast

from .helpers import WEIGHTS, Linear, nf4_reference


def test_disabled_context(device):
    model = Linear()
    with quantization_autocast(enabled=False):
        np.testing.assert_array_equal(model(Tensor(np.eye(2))).numpy(), WEIGHTS)


@pytest.mark.xfail(strict=True, reason="K-021")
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
