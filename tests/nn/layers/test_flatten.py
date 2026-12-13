"""Flatten preserves the batch axis and routes gradients to the original positions."""

from math import prod

import numpy as np
import pytest
import torch

from lunarlearn.nn.layers.flatten import Flatten
from tests.helpers import assert_close_torch, to_torch


_SHAPES = [(2, 3), (2, 3, 4), (2, 3, 2, 4), (2, 3, 1, 2, 4)]


@pytest.mark.parametrize("shape", _SHAPES, ids=["2d", "3d", "4d", "5d"])
def test_flatten_matches_torch(lunar, shape):
    values = np.arange(prod(shape), dtype=np.float64).reshape(shape)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    out = Flatten()(x)
    expected = torch.flatten(ref_x, start_dim=1)
    upstream = np.linspace(-1.0, 2.0, values.size).reshape(expected.shape)
    out.backward(upstream)
    expected.backward(to_torch(upstream))

    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("shape", [
    pytest.param(_SHAPES[0], marks=pytest.mark.xfail(strict=True, reason="K-322"), id="2d"),
    pytest.param(_SHAPES[1], marks=pytest.mark.xfail(strict=True, reason="K-322"), id="3d"),
    pytest.param(_SHAPES[2], id="4d"),
    pytest.param(_SHAPES[3], marks=pytest.mark.xfail(strict=True, reason="K-322"), id="5d"),
])
def test_flatten_initialization_records_shape(lunar, shape):
    layer = Flatten()
    layer.initialize(shape[1:])
    assert layer.output_shape == (prod(shape[1:]),)
    assert layer.nodes == prod(shape[1:])
