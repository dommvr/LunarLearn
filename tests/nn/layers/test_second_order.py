"""Differentiate normalization with respect to inputs, affine parameters and upstream seeds."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.nn.layers import BatchNorm2D, GroupNorm, InstanceNorm, LayerNorm, RMSNorm
from lunarlearn.nn.normalization.spectralnorm import SpectralNorm
from lunarlearn.nn.normalization.weightnorm import WeightNorm
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.test_second_order import _captured_arrays, _compare_derivatives
from tests.helpers import assert_close_torch, to_torch

_EPS = .013


def _check(lunar, layer, xs, txs, ref):
    actual = layer(xs[0])
    assert_close_torch(actual, ref)
    for node in actual._topological_order():
        existing = _captured_arrays((node._prev, node._backward), set())
        assert _captured_arrays(node._tensor_rules, set()) <= existing
    _compare_derivatives(lunar, (actual,), (ref,), xs, txs)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["layer", "singleton", "group", "instance", "rms", "batch", "eval"])
def test_normalization(lunar, ops_backend, kind, dtype):
    ops_backend.set_dtype(dtype)
    shape = (2, 4, 3, 1 if kind == "singleton" else 4)
    for custom in ([False, True] if ops_backend.get_device() == "gpu" else [False]):
        with ops_backend.custom_kernels(custom):
            rng = np.random.default_rng(42)
            x = lunar.Tensor(rng.normal(size=shape), requires_grad=True)
            layer = {
                "layer": LayerNorm, "singleton": LayerNorm, "group": lambda **kw: GroupNorm(2, **kw),
                "instance": lambda **kw: InstanceNorm(2, **kw), "rms": lambda **kw: RMSNorm((4,), **kw),
                "batch": BatchNorm2D, "eval": BatchNorm2D,
            }[kind](epsilon=_EPS)
            layer(x.detach())
            if kind == "eval":
                layer.eval()
            params = (layer.W,) if kind == "rms" else (layer.W, layer.b)
            for p in params:
                p.data[...] = ops_backend.xp.asarray(rng.normal(size=p.shape))
            xs = (x, *params)
            txs = tuple(to_torch(t.data, requires_grad=True) for t in xs)
            tx, w = txs[:2]
            if kind == "rms":
                ref = F.rms_norm(tx, w.shape, w, _EPS)
            else:
                b = txs[2]
                if kind in ("layer", "singleton"):
                    ref = F.layer_norm(tx, w.shape, w, b, _EPS)
                elif kind == "group":
                    ref = F.group_norm(tx, 2, w.flatten(), b.flatten(), _EPS)
                elif kind == "instance":
                    ref = F.instance_norm(tx, weight=w.flatten(), bias=b.flatten(), eps=_EPS)
                else:
                    stats = (None, None) if kind == "batch" else (
                        to_torch(layer.running_mean.flatten()), to_torch(layer.running_var.flatten())
                    )
                    ref = F.batch_norm(tx, *stats, w.flatten(), b.flatten(), kind == "batch", eps=_EPS)
            _check(lunar, layer, xs, txs, ref)


@pytest.mark.parametrize("normalization", [SpectralNorm, WeightNorm])
def test_parametrized_layer_norm(lunar, ops_backend, normalization):
    rng = np.random.default_rng(10)
    x = lunar.Tensor(rng.normal(size=(2, 3, 4)), requires_grad=True)
    layer = LayerNorm(axis=(1, 2), epsilon=_EPS)
    layer.initialize(x.shape)
    layer.W.data[...] = ops_backend.xp.asarray(rng.normal(size=(3, 4)))
    transform = normalization(layer.W, dim=0)
    xs = (x, layer.W, layer.b)
    if normalization is WeightNorm:
        xs += (transform.g,)
    txs = tuple(to_torch(t.data, requires_grad=True) for t in xs)
    tx, w, b = txs[:3]
    if normalization is WeightNorm:
        weight = txs[3] * F.normalize(w, dim=1)
    else:
        # Only the matrix in u.T @ W @ v contributes a derivative.
        with torch.no_grad():
            v = F.normalize(w.T @ to_torch(transform.u), dim=0)
            u = F.normalize(w @ v, dim=0)
        weight = w / (u.T @ w @ v)
    _check(lunar, layer, xs, txs, F.layer_norm(tx, w.shape, weight, b, _EPS))
