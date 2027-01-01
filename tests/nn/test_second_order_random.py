"""Higher derivatives of random graphs with activations, windows, normalization and losses."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.nn.layers._normalization import _affine_normalize, _rms_normalize
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch

SHAPE = (2, 4, 2, 2)


def _convolve(ops, a, b):
    # W @ columns with the batch axis last, the layout used by Conv2D
    columns = ops.im2col(ops.pad(a, ((0, 0), (0, 0), (0, 1), (0, 1))), (2, 2), 1)
    weights = ops.concatenate([b, b], axis=0).reshape(4, 16)
    return ops.transpose((weights @ columns).reshape(4, 2, 2, 2), (3, 0, 1, 2)) * 0.3


def _torch_convolve(a, b):
    return F.conv2d(F.pad(a, (0, 1, 0, 1)), torch.cat([b, b]).reshape(4, 4, 2, 2)) * 0.3


def _resize(ops, a, _):
    return ops.avg_pool2d(ops.upsample(a, 3, "bilinear"), 3, 3, 0)


def _torch_resize(a, _):
    return F.avg_pool2d(F.interpolate(a, scale_factor=3, mode="bilinear", align_corners=True), 3)


def _attend(ops, a, b):
    q, k = a.reshape(2, 4, 4), b.reshape(2, 4, 4)
    return (ops.softmax(q @ ops.transpose(k, (0, 2, 1)), axis=-1) @ q).reshape(SHAPE)


def _torch_attend(a, b):
    q, k = a.reshape(2, 4, 4), b.reshape(2, 4, 4)
    return ((q @ k.mT).softmax(-1) @ q).reshape(SHAPE)


def _torch_group_norm(a, b):
    # Written out, because F.instance_norm has no third derivative
    centered = a - a.mean((2, 3), keepdim=True)
    return centered / (centered.square().mean((2, 3), keepdim=True) + 0.3).sqrt() * b + a[:1]


def _torch_focal(a, b):
    loss = F.binary_cross_entropy_with_logits(a, b.sigmoid(), reduction="none")
    return (loss * (-torch.expm1(-loss)) ** 2).mean() * a


# The same function of two (2, 4, 2, 2) operands for LunarLearn and PyTorch.
OPERATIONS = {
    "tanh": (lambda ops, a, b: ops.tanh(a) * b, lambda a, b: a.tanh() * b),
    "sigmoid": (lambda ops, a, b: ops.sigmoid(a) * b, lambda a, b: a.sigmoid() * b),
    "log-sigmoid": (lambda ops, a, b: ops.log_sigmoid(a) + b, lambda a, b: F.logsigmoid(a) + b),
    "relu-elu": (lambda ops, a, b: ops.relu(a) * ops.elu(b, 0.7), lambda a, b: a.relu() * F.elu(b, 0.7)),
    "log-softmax": (lambda ops, a, b: ops.log_softmax(a, axis=1) * b * 0.3,
                    lambda a, b: a.log_softmax(1) * b * 0.3),
    "convolution": (_convolve, _torch_convolve),
    "resize": (_resize, _torch_resize),
    "attention": (_attend, _torch_attend),
    "group-norm": (lambda ops, a, b: _affine_normalize(a, b, a[:1], 0.3, axis=(2, 3))[0],
                   _torch_group_norm),
    "rms-norm": (lambda ops, a, b: _rms_normalize(a, b[:1], 0.3, axis=-1),
                 lambda a, b: a / (a.square().mean(-1, keepdim=True) + 0.3).sqrt() * b[:1]),
    "focal": (lambda ops, a, b: ops.focal(a, ops.sigmoid(b)) * a, _torch_focal),
    "cross-entropy": (lambda ops, a, b: ops.cross_entropy(a.reshape(8, 4), ops.softmax(b.reshape(8, 4), axis=1)) * b,
                      lambda a, b: F.cross_entropy(a.reshape(8, 4), b.reshape(8, 4).softmax(1)) * b),
}
NAMES = tuple(OPERATIONS)


def _graph(seed):
    """Draw a chain that uses every third operation of a shuffled list."""
    rng = np.random.default_rng(seed)
    order = np.random.default_rng(seed // 3).permutation(len(NAMES))[seed % 3::3]
    return [(OPERATIONS[NAMES[k]], int(rng.integers(max(0, n - 2), n)), int(rng.integers(n)))
            for n, k in enumerate(order, start=2)]


def _evaluate(steps, inputs, ops=None):
    values = list(inputs)
    for (ours, theirs), i, j in steps:
        values.append(ours(ops, values[i], values[j]) if ops else theirs(values[i], values[j]))
    # Keep every step on the path. A cube has a nonzero third derivative.
    return sum((v * v * v).mean() for v in values)


@pytest.mark.parametrize("seed", range(6))
def test_random_network_up_to_third_order(lunar, ops_backend, seed):
    rng = np.random.default_rng(seed)
    steps = _graph(seed)
    xs = tuple(lunar.Tensor(rng.normal(size=SHAPE), requires_grad=True) for _ in range(2))
    txs = tuple(to_torch(x, requires_grad=True) for x in xs)
    y, ty = _evaluate(steps, xs, lunar.ops), _evaluate(steps, txs)
    for _ in range(3):
        assert_close_torch(y, ty)
        grads = lunar.autograd.grad(y, xs, create_graph=True)
        refs = torch.autograd.grad(ty, txs, create_graph=True)
        for actual, ref in zip(grads, refs, strict=True):
            assert_close_torch(actual, ref)
        # Project on a new direction, so that the next order is a product with it.
        directions = [rng.normal(size=SHAPE) for _ in xs]
        y = sum((g * lunar.Tensor(d)).sum() for g, d in zip(grads, directions, strict=True))
        ty = sum((g * torch.from_numpy(d)).sum() for g, d in zip(refs, directions, strict=True))


def test_random_network_finite_differences(lunar, ops_backend):
    steps = _graph(1)
    rng = np.random.default_rng(1)
    starts, slopes, seeds = ([lunar.Tensor(rng.normal(size=SHAPE)) for _ in range(2)] for _ in range(3))

    def gradient(s, t):
        # Finite differences pass untracked values, but the inner gradient needs a graph.
        s = s if s.requires_grad else lunar.Tensor(s, requires_grad=True)
        xs = [x + s * d for x, d in zip(starts, slopes, strict=True)]
        grads = lunar.autograd.grad(_evaluate(steps, xs, lunar.ops), xs, create_graph=True)
        return (grads[0] * seeds[0]).sum() + (grads[1] * seeds[1]).sum() * t

    check_grad(gradient, [0.1, 0.7])
