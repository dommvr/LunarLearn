"""Dropout masks, inverted scaling and evaluation behavior."""

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers.dropout import Dropout
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("keep_prob,options", [(0.8, {}), (0.5, {"keep_prob": 0.5})])
def test_dropout_seeded_mask_scale_and_gradient(lunar, keep_prob, options):
    values = np.arange(1.0, 25.0).reshape(4, 6)
    upstream = np.linspace(-2.0, 3.0, values.size).reshape(values.shape)
    seed = 23
    mask = np.random.RandomState(seed).random_sample(values.shape) < keep_prob
    assert mask.any() and not mask.all()

    layer = Dropout(**options)
    layer.initialize(values.shape[1:])
    layer.eval()
    layer.train()
    x = lunar.Tensor(values, requires_grad=True)
    backend.set_seed(seed)
    out = layer(x)
    out.backward(upstream)

    assert layer.output_shape == values.shape[1:]
    np.testing.assert_array_equal(out.data == 0, ~mask)
    assert_close_torch(out, values * mask / keep_prob)
    assert_close_torch(x.grad, upstream * mask / keep_prob)


def test_dropout_preserves_mean_in_training(lunar):
    keep_prob = 0.6
    values = np.full((256, 64), 3.0)
    out = Dropout(keep_prob)(lunar.Tensor(values))

    # Var(X * Bernoulli(p) / p) = X**2 * (1 - p) / p for constant X.
    standard_error = 3.0 * np.sqrt((1 - keep_prob) / (keep_prob * values.size))
    assert out.data.mean() == pytest.approx(values.mean(), abs=6 * standard_error)


@pytest.mark.parametrize("keep_prob,training", [
    pytest.param(0.5, False, id="eval"),
    pytest.param(1.0, True, marks=pytest.mark.xfail(strict=True, reason="K-321"), id="keep-all"),
])
def test_dropout_identity_forward_and_backward(lunar, keep_prob, training):
    values = np.arange(1.0, 13.0).reshape(3, 4)
    upstream = np.linspace(-2.0, 1.0, values.size).reshape(values.shape)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    layer = Dropout(keep_prob)
    if not training:
        layer.eval()

    out = layer(x)
    expected = F.dropout(ref_x, p=1 - keep_prob, training=training)
    out.backward(upstream)
    expected.backward(to_torch(upstream))
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("keep_prob", [0, -0.5, 1.1, "half"])
def test_dropout_rejects_invalid_keep_probability(lunar, keep_prob):
    with pytest.raises(ValueError, match="keep_prob"):
        Dropout(keep_prob)
