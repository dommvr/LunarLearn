"""Independent NCHW branch graphs with shared numerical inputs and weights."""

from inspect import Parameter, signature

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
BLOCKS = [
    Inception, InceptionV1Block,
    pytest.param(InceptionV2Block),
    pytest.param(InceptionResNetBlock),
    pytest.param(InceptionResNeXtBlock),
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
    bias = options.get("bias")
    if bias is None:
        bias = cls is Inception or options.get("norm_layer", BatchNorm2D) is None
    outputs = []
    assert len(block.branches) == len(SPECS[cls])
    for i, (branch, spec) in enumerate(zip(block.branches, SPECS[cls], strict=True)):
        z = x
        if i == 3:
            pool = F.max_pool2d if options.get("pool_type", "max") == "max" else F.avg_pool2d
            z = pool(x, 3, 1, 1)
        layers = iter(m for m in branch.modules() if isinstance(m, (Conv2D, BatchNorm2D)))
        for n, kernel in spec:
            if cls is InceptionV1Block and kernel == 5:
                kernel = options.get("kernel_5x5", 5)
            groups = options.get("cardinality", 32) if cls is InceptionResNeXtBlock and kernel == 3 else 1
            z = conv(z, next(layers), n, kernel, groups, bias)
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
        residual = conv(out, block.expand, x.shape[1], 1)
        out = activate(x + options.get("scale", 0.1) * residual)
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
    pytest.param(InceptionV2Block, dict(pool_type="avg", norm_layer=None, activation="tanh")),
    pytest.param(InceptionResNetBlock, dict(scale=0.37, norm_layer=None, activation="tanh")),
    pytest.param(InceptionResNeXtBlock, dict(cardinality=4, scale=0.23, norm_layer=None, activation="tanh")),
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
    block = _make(cls) if cls is Inception else _make(cls, norm_layer=None)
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


RESIDUAL = [InceptionResNetBlock, InceptionResNeXtBlock]


@pytest.mark.parametrize("cls", RESIDUAL)
def test_residual_width_and_count(lunar, cls):
    block = _make(cls)
    c = 3
    _check(block, (2, c, 4, 5), {})
    if cls is InceptionResNetBlock:
        kernels = c * (2 + 3 + 2) + 3 * 4 * 9 + 2 * 3 * 25
        norms = 2 * (2 + 3 + 4 + 2 + 3)
        width = 2 + 4 + 3
    else:
        kernels = c * (2 + 32) + (32 // 32) * 32 * 9
        norms = 2 * (2 + 32 + 32)
        width = 2 + 32
    assert block.count_parameters() == kernels + norms + (width + 1) * c
    _check(block, (1, c, 3, 2), {})


@pytest.mark.parametrize("cls", RESIDUAL)
def test_negative_residual(lunar, cls):
    block = _make(cls, activation=None, scale=0.25)
    x = _input(2, 3, 4, 5)
    with backend.no_grad():
        block(x)
        block.expand.W.data.fill(0)
        block.expand.b.data.fill(-2)
        y = block(x)
        assert np.all(y.data < x.data)
        np.testing.assert_allclose(y.data, x.data - 0.5)


@pytest.mark.parametrize("cls", [InceptionV1Block, InceptionV2Block, *RESIDUAL])
@pytest.mark.parametrize("norm", [BatchNorm2D, None])
def test_branch_bias(lunar, cls, norm):
    block = _make(cls, norm_layer=norm)
    with backend.no_grad():
        block(_input(2, 3, 4, 5))
    for branch in block.branches:
        for layer in branch.modules():
            if isinstance(layer, Conv2D):
                assert (layer.b is None) == (norm is not None)
    if cls in RESIDUAL:
        assert block.expand.b is not None


@pytest.mark.parametrize("norm, bias", [(BatchNorm2D, True), (None, False), (BatchNorm2D, None), (None, None)])
def test_v1_bias(lunar, norm, bias):
    options = dict(norm_layer=norm, bias=bias)
    _check(_make(InceptionV1Block, **options), (2, 3, 4, 5), options)


@pytest.mark.parametrize("norm", [BatchNorm2D, None])
def test_googlenet_3a(lunar, norm):
    block = InceptionV1Block(64, 96, 128, 16, 32, 32, norm_layer=norm)
    with backend.no_grad():
        assert block(_input(2, 192, 3, 4)).shape == (2, 256, 3, 4)
    kernels = 192 * (64 + 96 + 16 + 32) + 96 * 128 * 9 + 16 * 32 * 25
    channels = 64 + 96 + 128 + 16 + 32 + 32
    assert block.count_parameters() == kernels + (1 if norm is None else 2) * channels


@pytest.mark.xfail(strict=True, reason="Z-104")
@pytest.mark.parametrize("kernel", [3, 5, 7])
def test_v1_kernel_5x5(lunar, kernel):
    options = dict(kernel_5x5=kernel)
    _check(_make(InceptionV1Block, **options), (2, 3, 4, 5), options)


@pytest.mark.xfail(strict=True, reason="Z-104")
def test_googlenet_3a_torchvision(lunar):
    block = InceptionV1Block(64, 96, 128, 16, 32, 32, kernel_5x5=3)
    with backend.no_grad():
        assert block(_input(2, 192, 3, 4)).shape == (2, 256, 3, 4)
    kernels = 192 * (64 + 96 + 16 + 32) + 96 * 128 * 9 + 16 * 32 * 9
    assert block.count_parameters() == kernels + 2 * (64 + 96 + 128 + 16 + 32 + 32)


@pytest.mark.xfail(strict=True, reason="Z-104")
def test_v1_kernel_5x5_argument(lunar):
    parameter = signature(InceptionV1Block).parameters["kernel_5x5"]
    assert parameter.default == 5 and parameter.kind is Parameter.KEYWORD_ONLY
    with pytest.raises(ValueError, match="kernel"):
        _make(InceptionV1Block, kernel_5x5=0)
