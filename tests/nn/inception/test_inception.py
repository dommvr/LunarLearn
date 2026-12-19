"""Independent NCHW branch graphs with shared numerical inputs and weights."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.inception import (
    Inception, InceptionResNetBlock, InceptionResNeXtBlock, InceptionV1Block, InceptionV2Block,
)
from lunarlearn.nn.layers import BatchNorm2D, Conv2D
from lunarlearn.nn.optim.optimizers import SGD
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

# Each branch specifies (output channels, kernel) in execution order.
BASE = [[(2, 1)], [(3, 3), (2, 5)], [(2, 3)]]
RES = [[(2, 1)], [(3, 1), (4, 3)], [(2, 1), (3, 5)]]
POOL = [[(1, 1)]]
V2 = [[(2, 1)], [(3, 1), (2, (1, 3)), (4, (3, 1))],
      [(2, 1), (4, (1, 5)), (3, (5, 1))], *POOL]
SPECS = {
    Inception: BASE,
    InceptionV1Block: RES + POOL,
    InceptionV2Block: V2,
    InceptionResNetBlock: RES,
    InceptionResNeXtBlock: [[(2, 1)], [(32, 1), (32, 3)]],
}
# K-402 masks ignored branch options (K-495) and missing projections (K-496).
K402 = pytest.mark.xfail(strict=True, reason="K-402")
BLOCKS = [
    Inception, InceptionV1Block,
    pytest.param(InceptionV2Block, marks=K402),
    pytest.param(InceptionResNetBlock, marks=K402),
    pytest.param(InceptionResNeXtBlock, marks=K402),
]


def _make(cls, **options):
    if cls is Inception:
        def conv(n, k):
            return Conv2D(n, k, padding="same")
        return cls(conv(2, 1), [conv(3, 3), conv(2, 5)], (conv(2, 3),), **options)
    return cls(*(n for branch in SPECS[cls] for n, _ in branch), **options)


def _input(*shape):
    return Tensor(np.random.randn(*shape).astype(backend.DTYPE), requires_grad=True)


def _reference(block, x, options):
    cls = type(block)
    pairs = []

    def copy(p):
        t = to_torch(p, requires_grad=True)
        pairs.append((p, t))
        return t

    def conv(z, layer, n, kernel, groups=1, bias=True):
        w = copy(layer.W)
        size = (kernel, kernel) if isinstance(kernel, int) else kernel
        assert w.shape == (groups, n // groups, z.shape[1] // groups, *size)
        assert (layer.b is not None) == bias
        b = copy(layer.b).flatten() if bias else None
        return F.conv2d(z, w.flatten(0, 1), b, padding="same", groups=groups)

    activate = {"relu": torch.relu, "tanh": torch.tanh}[options.get("activation", "relu")]
    outputs = []
    assert len(block.branches) == len(SPECS[cls])
    for i, (branch, spec) in enumerate(zip(block.branches, SPECS[cls], strict=True)):
        z = x
        if i == 3:
            pool = F.max_pool2d if options.get("pool_type", "max") == "max" else F.avg_pool2d
            z = pool(x, 3, 1, 1)
        layers = iter(m for m in branch.modules() if isinstance(m, (Conv2D, BatchNorm2D)))
        for n, kernel in spec:
            groups = options.get("cardinality", 32) if cls is InceptionResNeXtBlock and kernel == 3 else 1
            z = conv(z, next(layers), n, kernel, groups, options.get("bias", True))
            if cls is not Inception:
                if options.get("norm_layer", BatchNorm2D) is not None:
                    norm = next(layers, None)
                    assert isinstance(norm, BatchNorm2D)
                    z = F.batch_norm(z, None, None, copy(norm.W).flatten(), copy(norm.b).flatten(), True)
                z = activate(z)
        assert next(layers, None) is None
        outputs.append(z)

    out = torch.cat(outputs, dim=options.get("axis", 1))
    if cls in (InceptionResNetBlock, InceptionResNeXtBlock):
        shortcut = x
        if x.shape[1] != out.shape[1]:
            branches = {m for branch in block.branches for m in branch.modules()}
            projection, = [m for m in block.modules() if isinstance(m, Conv2D) and m not in branches]
            shortcut = conv(x, projection, out.shape[1], 1, bias=projection.b is not None)
        out = activate(shortcut + options.get("scale", 0.1) * out)
    return out, pairs


def _check(block, shape, options):
    block.zero_grad()
    x = _input(*shape)
    y = block(x)
    ref = to_torch(x, requires_grad=True)
    expected, pairs = _reference(block, ref, options)
    assert y.device == backend.get_device() and y.data.dtype == backend.DTYPE
    assert {id(p) for p in block.parameters()} == {id(p) for p, _ in pairs}
    assert_close_torch(y, expected)
    seed = _input(*y.shape) / np.sqrt(y.data.size)
    (y * seed).sum().backward()
    expected.backward(to_torch(seed))
    for p, t in [(x, ref), *pairs]:
        assert isinstance(p.data, backend.xp.ndarray) and p.data.dtype == backend.DTYPE
        assert p.grad is not None and t.grad is not None
        assert_close_torch(p.grad, t.grad)


@pytest.mark.parametrize("cls", BLOCKS)
def test_branches(lunar, cls):
    block = _make(cls)
    channels = sum(branch[-1][0] for branch in SPECS[cls])
    _check(block, (2, channels, 4, 5), {})
    _check(block, (1, channels, 3, 2), {})


@pytest.mark.parametrize("cls, options", [
    (Inception, dict(axis=3)),
    (InceptionV1Block, dict(pool_type="avg", norm_layer=None, activation="tanh", bias=False, axis=-3)),
    pytest.param(InceptionV2Block, dict(pool_type="avg", norm_layer=None, activation="tanh"), marks=K402),
    pytest.param(InceptionResNetBlock, dict(scale=0.37, norm_layer=None, activation="tanh"), marks=K402),
    pytest.param(InceptionResNeXtBlock, dict(cardinality=4, scale=0.23, norm_layer=None, activation="tanh"), marks=K402),
])
def test_options_and_projection(lunar, cls, options):
    _check(_make(cls, **options), (2, 3, 4, 5), options)


@pytest.mark.parametrize("cls", BLOCKS)
def test_restore(lunar, cls):
    source = _make(cls)
    x = _input(2, 3, 4, 5)
    with backend.no_grad():
        source(x)
        source.eval()
        expected = source(x)
        clone = _make(cls)
        clone.load_state_dict(source.state_dict())
        clone.eval()
        assert_close_torch(clone(x), expected)
        for p, q in zip(source.parameters(), clone.parameters(), strict=True):
            assert_close_torch(p, q)


@pytest.mark.parametrize("cls", BLOCKS)
def test_settings(lunar, cls):
    block = _make(cls)
    layers = [m for m in block.modules() if isinstance(m, Conv2D)]
    for layer in layers:
        layer.set_param("W", frozen=True, lr_scale=0.25)
        layer.set_param("b", decay_exempt=True)
    block(_input(2, 3, 4, 5))
    assert layers
    for layer in layers:
        assert layer.W.frozen and layer.W.lr_scale == 0.25 and layer.b.decay_exempt


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("cls", BLOCKS)
def test_gpu(ops_backend, cls):
    backend.set_dtype("float32")
    _check(_make(cls), (2, 3, 4, 5), {})


@pytest.mark.slow
def test_overfit_batch(lunar):
    block = InceptionV1Block(2, 2, 2, 2, 2, 2, norm_layer=None, activation="tanh")
    optimizer = SGD(0.5)
    x = _input(2, 3, 3, 4)
    # All four branches can learn a pointwise map on spatially constant images.
    x = Tensor(np.broadcast_to(x.data[:, :, :1, :1], x.shape).copy())
    target = Tensor(np.broadcast_to(np.array([-0.4, 0.4])[:, None, None, None], (2, 8, 3, 4)).copy())
    for _ in range(300):
        block.zero_grad()
        loss = ((block(x) - target) ** 2).mean()
        loss.backward()
        optimizer.step(block.parameters())
    assert loss.item() < 0.001
