"""Elementwise ReLU shape and gradient contracts."""

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.nn.layers.relu import ReLU
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("shape", [(2, 4), (2, 1, 2, 2)], ids=["2d", "4d"])
def test_relu_matches_torch_away_from_zero(lunar, shape):
    values = np.array([-3.0, 2.0, -0.5, 4.0, 1.0, -2.0, 1.5, -1.0]).reshape(shape)
    upstream = np.linspace(-2.0, 1.0, values.size).reshape(shape)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    out, expected = ReLU()(x), F.relu(ref_x)
    out.backward(upstream)
    expected.backward(to_torch(upstream))

    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.xfail(strict=True, reason="K-113")
def test_relu_gradient_at_zero(lunar):
    values = np.array([[0.0]])
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    out, expected = ReLU()(x), F.relu(ref_x)
    out.backward(np.array([[2.0]]))
    expected.backward(to_torch([[2.0]]))
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("shape", [
    pytest.param((4,), marks=pytest.mark.xfail(strict=True, reason="K-324"), id="2d"),
    pytest.param((1, 2, 2), id="4d"),
])
def test_relu_initialization_records_shape(lunar, shape):
    layer = ReLU()
    layer.initialize(shape)
    assert layer.output_shape == shape
