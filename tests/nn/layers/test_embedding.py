"""Token and patch embeddings against CPU PyTorch."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import (
    ClassEncoding, ConvPatchEmbedding, Dropout, Embedding, PatchEmbedding, PatchMerging,
    PositionalEncoding,
)
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


@pytest.fixture
def device(ops_backend):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    return backend.get_device()


def _leaf(value):
    return to_torch(value, requires_grad=True)


def _check(out, expected, pairs):
    assert out.device == backend.get_device()
    assert_close_torch(out, expected)
    grad = np.random.default_rng(42).normal(size=out.shape).astype(out.dtype)
    out.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    for param, ref in pairs:
        assert backend.device_of(param.data) == out.device
        assert_close_torch(param.grad, ref.grad)


def _restore(layer, fresh, x, *args):
    fresh.load_state_dict(layer.state_dict())
    assert_close_torch(fresh(x, *args), layer(x, *args))


def _ids(values):
    return Tensor(np.asarray(values), dtype=backend.xp.int64)


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("padding", [None, 1])
# Padding backward also hits K-098 after initialization.
def test_lookup(device, matrix, padding):
    def make():
        return Embedding(6, 4) if padding is None else Embedding(6, 4, padding_idx=padding)

    layer = make()
    for values in ([2, 1, 2, 5, 1, 0], [1, 2, 2, 3]):
        ids = np.array(values)
        if matrix:
            ids = ids.reshape(-1, 2)
        layer.zero_grad()
        out = layer(_ids(ids))
        ref = torch.nn.Embedding(6, 4, padding_idx=padding, dtype=to_torch(layer.W).dtype)
        if padding is not None:
            assert_close_torch(layer.W.data[padding], ref.weight[padding])
        ref.weight.detach().copy_(to_torch(layer.W))
        _check(out, ref(torch.tensor(ids)), [(layer.W, ref.weight)])
    _restore(layer, make(), _ids(ids))


@pytest.mark.parametrize("index", [-1, 6])
# After initialization, negative indices and CuPy overflow wrap around (K-450).
def test_index_bounds(device, index):
    with pytest.raises((IndexError, ValueError), match=rf"{index}\b"):
        Embedding(6, 4, None)(_ids([index]))


@pytest.mark.xfail(strict=True, reason="K-910")
def test_array_input(device):
    # Dense, LayerNorm, Dropout and convolutions also take a plain array of the current device.
    layer = Embedding(6, 4)
    ids = backend.xp.asarray([[1, 5, 2], [0, 1, 1]])
    out = layer(ids)
    weight = _leaf(layer.W)
    _check(out, F.embedding(torch.tensor([[1, 5, 2], [0, 1, 1]]), weight), [(layer.W, weight)])
    with pytest.raises(IndexError, match=r"6\b"):
        layer(ids + 1)


# A grid of token IDs reaches indexing and backward even before K-294 is fixed.
def test_negative_grid_index(device):
    with pytest.raises((IndexError, ValueError), match=r"-1\b"):
        Embedding(6, 4, None)(_ids([[[0, -1]]]))


def test_padding_grid_gradient(device):
    ids = np.array([[[1, 0], [2, 1]]])
    layer = Embedding(6, 4, padding_idx=0)
    out = layer(_ids(ids))
    weight = _leaf(layer.W)
    expected = F.embedding(torch.tensor(ids), weight, padding_idx=0)
    _check(out, expected, [(layer.W, weight)])


@pytest.mark.parametrize("training", [False, True])
def test_embedding_dropout(lunar, training):
    layer = Embedding(6, 4, None, keep_prob=0.4)
    ids = _ids([[1, 2, 2], [4, 5, 3]])
    layer(ids)
    dropout = Dropout(0.4)
    if not training:
        layer.eval()
        dropout.eval()
    np.random.seed(18)
    expected = dropout(layer.W.to_compute()[ids])
    expected.sum().backward()
    grad = layer.W.grad.copy()
    layer.zero_grad()
    np.random.seed(18)
    out = layer(ids)
    out.sum().backward()
    assert_close_torch(out, expected)
    assert_close_torch(layer.W.grad, grad)


@pytest.mark.parametrize("mode", ["sinusoidal", "learnable"])
def test_positions(device, mode):
    layer = PositionalEncoding(5, 7, mode)
    for n, length in [(3, 2), (1, 7)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(n, length, 5), requires_grad=True)
        tx = _leaf(x)
        out = layer(x)
        pairs = [(x, tx)]
        if mode == "sinusoidal":
            freq = 10000 ** (-torch.arange(0, 5, 2).double() / 5)
            angles = torch.outer(torch.arange(length).double(), freq)
            encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :5].to(tx)
        else:
            p = _leaf(layer.P)
            pairs.append((layer.P, p))
            encoding = p[:length]
        _check(out, tx + encoding, pairs)
    if mode == "learnable":
        _restore(layer, PositionalEncoding(5, 7, mode), x)


@pytest.mark.parametrize("mode", ["rotary", "alibi", "relative", "none"])
def test_position_passthrough(lunar, mode):
    x = Tensor(np.random.randn(2, 3, 4), requires_grad=True)
    tx = _leaf(x)
    _check(PositionalEncoding(4, 5, mode)(x), tx, [(x, tx)])


@pytest.mark.parametrize("mode", ["sinusoidal", "learnable"])
def test_position_limit(lunar, mode):
    with pytest.raises(ValueError) as error:
        PositionalEncoding(4, 7, mode)(Tensor(np.ones((2, 9, 4))))
    assert "9" in str(error.value) and "7" in str(error.value)
    assert "max_len" in str(error.value)


def test_position_mode(lunar):
    with pytest.raises(ValueError) as error:
        PositionalEncoding(4, 7, "unknown")(Tensor(np.ones((2, 3, 4))))
    for mode in ("sinusoidal", "learnable", "rotary", "alibi", "relative", "none"):
        assert mode in str(error.value)


@pytest.mark.parametrize("distillation", [False, True])
def test_class_tokens(device, distillation):
    layer = ClassEncoding(distillation)
    for n, length in [(3, 5), (1, 2)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(n, length, 4), requires_grad=True)
        out = layer(x)
        tx = _leaf(x)
        params = [layer.cls_token] + ([layer.dist_token] if distillation else [])
        pairs = [(p, _leaf(p)) for p in params]
        tokens = [p.repeat(n, 1, 1) for _, p in pairs]
        _check(out, torch.cat([*tokens, tx], dim=1), [(x, tx), *pairs])


@pytest.mark.parametrize("distillation", [False, True])
# After expand succeeds, pending state is lost (K-304).
def test_class_state(lunar, distillation):
    layer = ClassEncoding(distillation)
    x = Tensor(np.random.randn(3, 5, 4))
    layer(x)
    _restore(layer, ClassEncoding(distillation), x)


@pytest.mark.parametrize("make, names", [
    # K-294 and K-295 also mask K-366.
    pytest.param(lambda: Embedding(6, 4, None), ["W"]),
    pytest.param(lambda: PositionalEncoding(4, 7, "learnable"), ["P"]),
    pytest.param(lambda: ClassEncoding(True), ["cls_token", "dist_token"]),
])
def test_embedding_settings(lunar, make, names):
    layer = make()
    for name in names:
        layer.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.25)
    layer(_ids([[1, 2]]) if isinstance(layer, Embedding) else Tensor(np.ones((2, 3, 4))))
    for name in names:
        p = getattr(layer, name)
        assert p.frozen and p.decay_exempt and p.lr_scale == 0.25


def _normalize(x, layer, pairs):
    if layer is None:
        return x
    w, b = _leaf(layer.W), _leaf(layer.b)
    pairs.extend([(layer.W, w), (layer.b, b)])
    return F.layer_norm(x, (x.size(-1),), w.flatten(), b.flatten())


@pytest.mark.parametrize("cls", [
    pytest.param(PatchEmbedding), ConvPatchEmbedding,
])
@pytest.mark.parametrize("norm", [False, True])
def test_patches(device, cls, norm):
    layer = cls(2, 5, norm)
    proj = layer.projection if cls is PatchEmbedding else layer.proj
    for shape in [(2, 3, 4, 6), (1, 3, 8, 4)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(*shape), requires_grad=True)
        out = layer(x)
        tx, w = _leaf(x), _leaf(proj.W)
        pairs = [(x, tx), (proj.W, w)]
        patches = F.conv2d(tx, w.reshape(5, 3, 2, 2), stride=2).flatten(2).transpose(1, 2)
        _check(out, _normalize(patches, layer.norm, pairs), pairs)
        _restore(layer, cls(2, 5, norm), x)


@pytest.mark.parametrize("cls", [
    pytest.param(PatchEmbedding),
    pytest.param(ConvPatchEmbedding),
])
@pytest.mark.parametrize("shape", [(1, 3, 5, 6), (1, 3, 4, 7)])
def test_partial_patch(lunar, cls, shape):
    with pytest.raises(ValueError):
        cls(2, 5)(Tensor(np.ones(shape)))


@pytest.mark.parametrize("norm", [False, True])
def test_swin_merge(device, norm):
    layer = PatchMerging((4, 6), 3, norm)
    for n, h, w in [(2, 4, 6), (1, 3, 5)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(n, h * w, 3), requires_grad=True)
        out = layer(x, h, w)
        tx, weight = _leaf(x), _leaf(layer.reduction.W)
        pairs = [(x, tx), (layer.reduction.W, weight)]
        # Swin orders the four corners by column, then row, then channel.
        grid = F.pad(tx.reshape(n, h, w, 3), (0, 0, 0, w % 2, 0, h % 2))
        windows = grid.unfold(1, 2, 2).unfold(2, 2, 2)
        merged = windows.permute(0, 1, 2, 5, 4, 3).reshape(n, -1, 12)
        _check(out, F.linear(_normalize(merged, layer.norm, pairs), weight), pairs)
        _restore(layer, PatchMerging(4, 3, norm), x, h, w)


@pytest.mark.parametrize("cls", [PatchEmbedding, ConvPatchEmbedding, PatchMerging])
def test_patch_settings(lunar, cls):
    if cls is PatchMerging:
        layer = cls((4, 6), 3)
        proj = layer.reduction
        args = (Tensor(np.ones((2, 24, 3))), 4, 6)
    else:
        layer = cls(2, 5)
        proj = layer.projection if cls is PatchEmbedding else layer.proj
        args = (Tensor(np.ones((2, 3, 4, 6))),)
    for child in (proj, layer.norm):
        child.set_param("W", frozen=True, decay_exempt=True, lr_scale=0.25)
    layer(*args)
    for child in (proj, layer.norm):
        assert child.W.frozen and child.W.decay_exempt and child.W.lr_scale == 0.25


@pytest.mark.parametrize("padding", [True, 6, -7])
def test_invalid_padding(lunar, padding):
    with pytest.raises(ValueError, match=str(padding)):
        Embedding(6, 4, padding_idx=padding)


@pytest.mark.parametrize("vocab, width", [(0, 4), (6, -1), (True, 4), (6, True)])
def test_invalid_dimensions(lunar, vocab, width):
    with pytest.raises(ValueError):
        Embedding(vocab, width)


@pytest.mark.parametrize("project", [False, pytest.param(True)])
@pytest.mark.parametrize("padding", [0, -1])
def test_padding_contributions(device, padding, project):
    from lunarlearn.core import ops

    ids = np.array([[2, padding % 6, 2], [1, 3, padding % 6]])
    layer = Embedding(6, 4, padding_idx=padding)
    layer(_ids(ids))
    assert not layer.W.data[padding].any()
    # A loaded or previously updated padding vector can be nonzero.
    layer.W.data[padding] = 0.4
    ref = torch.nn.Embedding(6, 4, padding_idx=padding, dtype=to_torch(layer.W).dtype)
    ref.weight.detach().copy_(to_torch(layer.W))
    out = layer(_ids(ids))
    expected = ref(torch.tensor(ids))
    if project:
        out = ops.matmul(out, ops.transpose(layer.W.to_compute(), (1, 0)))
        expected = F.linear(expected, ref.weight)
    _check(out, expected, [(layer.W, ref.weight)])
    assert bool(ref.weight.grad[padding].any()) == project


def test_patch_merging_length(lunar):
    layer = PatchMerging((3, 4), 2)
    with pytest.raises(ValueError, match="L=11.*H=3.*W=4"):
        layer(Tensor(np.zeros((1, 11, 2))), 3, 4)
