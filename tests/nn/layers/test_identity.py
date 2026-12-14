"""Identity preserves values, shapes and incoming gradients."""

from math import prod

import numpy as np
import pytest
from torch import nn

from lunarlearn.nn.layers.identity import Identity
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 3, 4)], ids=["2d", "4d"])
def test_identity_matches_torch(lunar, shape):
    values = np.linspace(-2.0, 3.0, prod(shape)).reshape(shape)
    upstream = np.linspace(1.0, -2.0, values.size).reshape(shape)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    out, expected = Identity()(x), nn.Identity()(ref_x)
    out.backward(upstream)
    expected.backward(to_torch(upstream))

    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)
