"""Activation layer dispatch and autograd against PyTorch."""

from functools import partial

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lunarlearn.nn.layers.activation import Activation
from tests.helpers import assert_close_torch, to_torch


def _square(x):
    return x * x


@pytest.mark.parametrize("options,reference", [
    pytest.param({}, nn.Identity(), id="default"),
    pytest.param({"activation": "tanh"}, torch.tanh, id="tanh"),
    pytest.param({"activation": "softmax"}, partial(F.softmax, dim=-1), id="softmax"),
    pytest.param({"activation": _square}, torch.square,
                 marks=pytest.mark.xfail(strict=True, reason="K-323"), id="callable"),
])
def test_activation_matches_torch(lunar, options, reference):
    values = np.linspace(-2.0, 1.5, 24).reshape(2, 3, 4)
    upstream = np.linspace(2.0, -1.0, values.size).reshape(values.shape)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    layer = Activation(**options)
    layer.initialize(values.shape[1:])
    out, expected = layer(x), reference(ref_x)
    out.backward(upstream)
    expected.backward(to_torch(upstream))

    assert layer.output_shape == values.shape[1:]
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


def test_activation_rejects_unknown_name(lunar):
    with pytest.raises(ValueError, match="missing_activation"):
        Activation("missing_activation")
