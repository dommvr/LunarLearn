"""Swin Transformer (Liu et al., sections 3.1-3.2) against CPU torch."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import LayerNorm, RMSNorm
from lunarlearn.nn.transformer import SwinBlock, SwinTransformer
from lunarlearn.nn.transformer.attention import WindowAttention
from lunarlearn.nn.transformer.utils.masks import get_shifted_window_mask
from lunarlearn.nn.transformer.utils.positional_encoding import get_relative_position_index
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.transformer.test_vit import _Weights, _autocast, _compare, _overfit
from tests.train.models.zoo_checks import waiting_layers


@pytest.fixture
def device(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    return ops_backend


def _tiles(h, w, m):
    for i in range(0, h, m):
        for j in range(0, w, m):
            yield slice(i, i + m), slice(j, j + m)


@pytest.mark.parametrize("m", [1, 2, 3])
# K-517 follows when the helpers are correctly bound.
def test_windows(lunar, m):
    h, width = 2 * m, 3 * m
    x = Tensor(np.arange(2 * h * width * 3).reshape(2, h, width, 3))
    block = SwinBlock(3, 1, m)
    windows = block._window_partition(x, m)
    expected = np.stack([image[r, c] for image in x.data for r, c in _tiles(h, width, m)])
    np.testing.assert_array_equal(windows.data, expected)
    restored = block._window_reverse(windows, m, h, width)
    np.testing.assert_array_equal(restored.data, x.data)


def _index(m):
    # Row-major displacement from key to query, translated to nonnegative indices.
    points = list(np.ndindex(m, m))
    return np.array([[(i - u + m - 1) * (2 * m - 1) + j - v + m - 1
                      for u, v in points] for i, j in points])


@pytest.mark.parametrize("m", [1, 2, 3, 7])
def test_relative_index(lunar, m):
    index = get_relative_position_index(m, m)
    assert np.issubdtype(index.dtype, np.integer)
    np.testing.assert_array_equal(index, _index(m))
    np.testing.assert_array_equal(np.unique(index), np.arange((2 * m - 1) ** 2))


def _mask(h, width, m, shift):
    # Positions on opposite sides of a cyclic seam came from different tiles.
    coords = np.indices((h, width)).transpose(1, 2, 0)
    wraps = (coords + shift) // [h, width]
    regions = np.stack([wraps[r, c].reshape(-1, 2) for r, c in _tiles(h, width, m)])
    blocked = (regions[:, None] != regions[:, :, None]).any(-1)
    return np.where(blocked, -100., 0.)


@pytest.mark.parametrize("m,shift", [(2, 1), (3, 1), (3, 2)])
# K-517 and K-520 follow region assignment.
def test_shift_mask(lunar, m, shift):
    actual = get_shifted_window_mask(2*m, 3*m, m, shift)
    np.testing.assert_array_equal(actual.data, _mask(2*m, 3*m, m, shift))


def _attention(layer, x, weights, heads, mask):
    qkv = weights.linear(x, layer.qkv).chunk(3, dim=-1)
    q, k, v = [z.unflatten(-1, (heads, -1)).transpose(1, 2) for z in qkv]
    scores = q @ k.transpose(-2, -1) / q.size(-1)**0.5
    bias = weights(layer.relative_bias_table)[_index(2)].permute(2, 0, 1)
    scores = scores + bias
    if mask is not None:
        # Windows are contiguous within each image, heads share the same mask.
        scores = scores + torch.as_tensor(mask, dtype=x.dtype).repeat(len(x)//len(mask), 1, 1)[:, None]
    z = scores.softmax(-1) @ v
    return weights.linear(z.transpose(1, 2).flatten(2), layer.proj)


@pytest.mark.parametrize("masked", [False, True])
# Masked batches also need K-520 and K-508.
def test_window_attention(device, masked):
    model = WindowAttention(8, 2, 2)
    mask = _mask(4, 6, 2, 1) if masked else None
    additive = Tensor(mask) if masked else None
    for batch in (2, 1):
        model.zero_grad()
        x = Tensor(np.random.randn(batch * 6, 4, 8), requires_grad=True)
        actual = model(x, mask=additive)
        expected = _compare(model, x, actual, lambda tx, w: _attention(model, tx, w, 2, mask))
    fresh = WindowAttention(8, 2, 2)
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(x, mask=additive), expected)


def test_relative_bias_settings(lunar):
    model = WindowAttention(8, 2, 2)
    model.set_param("relative_bias_table", frozen=True, decay_exempt=True, lr_scale=0.25)
    model.initialize((4, 8))
    p = model.relative_bias_table
    assert p.frozen and p.decay_exempt and p.lr_scale == 0.25


def _residual_mlp(block, x, w):
    hidden = w.linear(w.norm(x, block.norm2), block.mlp[0])
    return x + w.linear(F.gelu(hidden, approximate="tanh"), block.mlp[1])


def _block(block, x, w, h, width, heads, shift):
    batch, _, channels = x.shape
    grid = w.norm(x, block.norm1).reshape(batch, h, width, channels)
    grid = grid.roll((-shift, -shift), (1, 2))
    tiles = list(_tiles(h, width, 2))
    windows = torch.stack([grid[:, r, c] for r, c in tiles], 1).reshape(-1, 4, channels)
    mask = _mask(h, width, 2, shift) if shift else None
    z = _attention(block.attn, windows, w, heads, mask)
    z = z.reshape(batch, len(tiles), 2, 2, channels)
    rows = [torch.cat(group.unbind(1), dim=2) for group in z.split(width//2, dim=1)]
    grid = torch.cat(rows, dim=1).roll((shift, shift), (1, 2))
    return _residual_mlp(block, x + grid.flatten(1, 2), w)


# Both paths also require K-518, K-517 and K-507. Shifted windows
# additionally need K-506, K-520, K-505 and K-508.
@pytest.mark.parametrize("shift", [
    pytest.param(0),
    pytest.param(1),
])
def test_swin_block(device, shift):
    model = SwinBlock(8, 2, 2, shift)
    for batch, h, width in [(2, 4, 6), (1, 6, 4)]:
        model.zero_grad()
        x = Tensor(np.random.randn(batch, h * width, 8), requires_grad=True)
        actual = model(x, h, width)
        expected = _compare(model, x, actual, lambda tx, w, h=h, width=width: _block(model, tx, w, h, width, 2, shift))
    fresh = SwinBlock(8, 2, 2, shift)
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(x, h, width), expected)


# Then K-506, K-517, K-520, K-505, K-518, K-507 and K-508.
def test_zero_attention(lunar):
    block = SwinBlock(8, 2, 2, 1)
    x = Tensor(np.random.randn(2, 24, 8))
    with backend.no_grad():
        block(x, 4, 6)
        for p in block.attn.parameters():
            p.data.fill(0)
        assert_close_torch(block(x, 4, 6), _residual_mlp(block, to_torch(x), _Weights(block)))


def _swin(**kwargs):
    return SwinTransformer(patch_size=2, n_classes=3, embed_dim=8, depths=[2, 1],
                           num_heads=[2, 4], window_size=2, mlp_ratio=1.5, **kwargs)


@pytest.mark.parametrize("name,default", [("depths", [2, 2, 6, 2]), ("num_heads", [3, 6, 12, 24])])
# K-035 follows construction.
def test_defaults(lunar, name, default):
    first = SwinTransformer()
    values = getattr(first, name)
    try:
        if isinstance(values, list):
            values[0] += 1
        else:
            setattr(first, name, (99, *values[1:]))
        assert list(getattr(SwinTransformer(), name)) == default
    finally:
        if isinstance(values, list):
            values[:] = default


# Then K-515 and K-516.
def test_stage_configuration(lunar):
    model = _swin()
    model.initialize((2, 2, 8, 8))
    assert [[b.shift_size for b in stage] for stage in (model.layers[0], model.layers[2])] == [[0, 1], [0]]
    assert [stage[0].mlp[0].nodes for stage in (model.layers[0], model.layers[2])] == [12, 24]


# Then K-513.
def test_custom_norm(lunar):
    class CustomNorm(LayerNorm):
        pass

    model = _swin(norm_layer=CustomNorm)
    model.initialize((1, 2, 8, 8))
    assert isinstance(model.norm, CustomNorm)
    for stage in (model.layers[0], model.layers[2]):
        for block in stage:
            assert isinstance(block.norm1, CustomNorm) and isinstance(block.norm2, CustomNorm)


# Then the stage failures below and K-512.
def test_no_final_norm(lunar):
    model = _swin(norm_layer=None, use_head=False)
    x = Tensor(np.random.randn(1, 2, 8, 8))
    actual = model(x)
    first, merge, last = model.layers
    z = merge(first(model.patch_embed(x), 4, 4), 4, 4)
    assert_close_torch(actual, to_torch(last(z, 2, 2)).mean(1))


# Then K-510 and K-521, in addition to the stage failures.
def test_new_grid(lunar):
    model = _swin()
    # The patch grid must come from the image, even when embed_dim differs from its side.
    assert model(Tensor(np.random.randn(2, 2, 16, 16))).shape == (2, 3)
    x = Tensor(np.random.randn(1, 2, 8, 16))
    actual = model(x)
    assert actual.shape == (1, 3)
    assert_close_torch(actual, _reference(model, to_torch(x), _Weights(model), True))


def _reference(model, x, w, head):
    width = x.size(-1) // 2
    patch = model.patch_embed
    x = F.conv2d(x, w(patch.proj.W).reshape(8, 2, 2, 2), stride=2).flatten(2).transpose(1, 2)
    x = w.norm(x, patch.norm)
    first, merge, last = model.layers
    for i in range(2):
        x = _block(first[i], x, w, 4, width, 2, i)
    grid = x.reshape(len(x), 4, width, 8)
    neighbors = [grid[:, r::2, c::2] for c in range(2) for r in range(2)]
    x = torch.cat(neighbors, -1).flatten(1, 2)
    x = w.linear(w.norm(x, merge.norm), merge.reduction)
    x = _block(last[0], x, w, 2, width//2, 4, 0)
    x = w.norm(x, model.norm).mean(1)
    return w.linear(x, model.head) if head else x


@pytest.mark.parametrize("head", [True, False])
# Then K-510, K-515/K-516, the block failures above and K-511.
def test_swin(device, head):
    def make():
        model = _swin(use_head=head, keep_prob=0.75)
        model.eval()
        return model

    model = make()
    for batch in (2, 1):
        model.zero_grad()
        x = Tensor(np.random.randn(batch, 2, 8, 8), requires_grad=True)
        actual = model(x)
        expected = _compare(model, x, actual, lambda tx, w: _reference(model, tx, w, head))
        with backend.no_grad():
            first, merge, last = model.layers
            z = first(model.patch_embed(x), 4, 4)
            assert z.shape == (batch, 16, 8)
            z = merge(z, 4, 4)
            assert z.shape == (batch, 4, 16)
            assert last(z, 2, 2).shape == (batch, 4, 16)
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(x), expected)


@pytest.mark.slow
# Same downstream failures as test_swin.
def test_swin_overfit(lunar):
    _overfit(_swin(), lambda m, x: m(x))


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
# Same downstream failures as test_swin.
def test_swin_autocast(ops_backend):
    ops_backend.set_dtype("float32")
    _autocast(_swin(), lambda m, x: m(x))


def _window_block(block, x, w, h, width, heads, m, shift):
    # Any window side m: cut the windows from the rolled grid and paste them back.
    batch, _, channels = x.shape
    grid = w.norm(x, block.norm1).reshape(batch, h, width, channels).roll((-shift, -shift), (1, 2))
    tiles = list(_tiles(h, width, m))
    windows = torch.stack([grid[:, r, c] for r, c in tiles], 1).reshape(-1, m * m, channels)
    q, k, v = [z.unflatten(-1, (heads, -1)).transpose(1, 2)
               for z in w.linear(windows, block.attn.qkv).chunk(3, dim=-1)]
    scores = q @ k.transpose(-2, -1) / q.size(-1)**0.5
    scores = scores + w(block.attn.relative_bias_table)[_index(m)].permute(2, 0, 1)
    if shift:
        scores = scores + torch.as_tensor(_mask(h, width, m, shift), dtype=x.dtype).repeat(batch, 1, 1)[:, None]
    z = w.linear((scores.softmax(-1) @ v).transpose(1, 2).flatten(2), block.attn.proj)
    z = z.reshape(batch, len(tiles), m, m, channels)
    out = torch.zeros_like(grid)
    for t, (r, c) in enumerate(tiles):
        out[:, r, c] = z[:, t]
    return _residual_mlp(block, x + out.roll((shift, shift), (1, 2)).flatten(1, 2), w)


@pytest.mark.parametrize("h,width,last_shift", [
    (16, 32, 2),
    (8, 8, 0),
    (8, 16, 0),
])
def test_window_four(device, h, width, last_shift):
    # Only the first stage shifts when the final grid is 4 x 4 or 4 x 8.
    model = SwinTransformer(patch_size=2, n_classes=3, embed_dim=8, depths=(2, 2),
                            num_heads=(2, 4), window_size=4, mlp_ratio=1.5)

    def reference(tx, w):
        z = F.conv2d(tx, w(model.patch_embed.proj.W).reshape(8, 2, 2, 2), stride=2)
        z = w.norm(z.flatten(2).transpose(1, 2), model.patch_embed.norm)
        first, merge, last = model.layers
        for i, block in enumerate(first):
            z = _window_block(block, z, w, h, width, 2, 4, 2 * i)
        grid = z.reshape(len(z), h, width, 8)
        z = torch.cat([grid[:, r::2, c::2] for c in range(2) for r in range(2)], -1).flatten(1, 2)
        z = w.linear(w.norm(z, merge.norm), merge.reduction)
        for i, block in enumerate(last):
            z = _window_block(block, z, w, h // 2, width // 2, 4, 4, last_shift * i)
        return w.linear(w.norm(z, model.norm).mean(1), model.head)

    for batch in (2, 1):
        model.zero_grad()
        x = Tensor(np.random.randn(batch, 2, 2 * h, 2 * width), requires_grad=True)
        _compare(model, x, model(x), reference)
    assert [[b.shift_size for b in stage] for stage in (model.layers[0], model.layers[2])] == [[0, 2], [0, 2]]


def test_shift_on_short_grid(device):
    block = SwinBlock(8, 2, 4, 2)
    for h, shift in [(4, 0), (8, 2)]:
        block.zero_grad()
        x = Tensor(np.random.randn(1, h * 8, 8), requires_grad=True)
        _compare(block, x, block(x, h, 8),
                 lambda tx, w, h=h, shift=shift: _window_block(block, tx, w, h, 8, 2, 4, shift))
        assert block.shift_size == 2


def test_shift_on_narrow_grid(device):
    # On an 8 x 4 grid only the width equals the window, so a rule checking H alone would still shift.
    block = SwinBlock(8, 2, 4, 2)
    for batch in (2, 1):
        block.zero_grad()
        x = Tensor(np.random.randn(batch, 32, 8), requires_grad=True)
        _compare(block, x, block(x, 8, 4), lambda tx, w: _window_block(block, tx, w, 8, 4, 2, 4, 0))
    assert block.shift_size == 2


@pytest.mark.parametrize("height,width,h,w", [(12, 12, 6, 6), (8, 8, 2, 2), (16, 12, 8, 6), (12, 16, 6, 8)])
def test_incomplete_windows(lunar, height, width, h, w):
    model = SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4)
    with backend.no_grad(), pytest.raises(ValueError, match=rf"grid {h}x{w}.*window_size=4"):
        model(Tensor(np.ones((1, 2, height, width))))


def test_grid_token_count(lunar):
    with pytest.raises(ValueError, match=r"31.*4x8.*window_size=4"):
        SwinBlock(8, 2, 4, 2)(Tensor(np.ones((1, 31, 8))), 4, 8)


def test_relative_bias_initialization(lunar):
    layer = WindowAttention(64, 8, 7)
    layer.initialize((49, 64))
    table = layer.relative_bias_table.data
    assert 0.018 < table.std() < 0.022
    assert abs(table.mean()) < 0.002


@pytest.mark.parametrize("h,w,stage,grid,choices", [
    (8, 8, 2, "2x2", ["16x16"]),
    (12, 12, 1, "6x6", ["16x16"]),
    (16, 24, 2, "4x6", ["16x16", "16x32"]),
    (19, 32, 1, "9x16", ["16x32", "32x32"]),
])
def test_image_size_hint(lunar, h, w, stage, grid, choices):
    model = SwinTransformer(patch_size=2, embed_dim=8, depths=(2, 2), num_heads=(2, 4), window_size=4)
    pattern = rf"{h}x{w}.*stage {stage}.*grid {grid}.*window_size=4.*multiple of 16"
    with pytest.raises(ValueError, match=pattern) as error:
        model(Tensor(np.ones((1, 3, h, w))))
    assert model.layers is None and model.patch_embed.proj.W is None
    for choice in choices:
        assert choice in str(error.value)


def test_stage_rmsnorm(device):
    model = _swin(norm_layer=RMSNorm)
    x = Tensor(np.random.randn(2, 3, 8, 8))
    y = model(x)
    assert y.shape == (2, 3)
    y.sum().backward()
    norms = [(model.norm, 16)]
    for stage, width in [(model.layers[0], 8), (model.layers[2], 16)]:
        for block in stage:
            norms.extend([(block.norm1, width), (block.norm2, width)])
    for layer, width in norms:
        assert isinstance(layer, RMSNorm) and layer.W.shape == (width,)
        assert layer.W.grad is not None and device.xp.isfinite(layer.W.grad).all() and layer.W.grad.any()
        layer.W.data[...] += device.xp.arange(width) / width
    model.eval()
    clone = _swin(norm_layer=RMSNorm)
    assert clone.load_state_dict(model.state_dict()) == ([], [])
    assert_close_torch(clone(x), model(x), rtol=0, atol=0)


def test_norm_without_axis(lunar):
    class CustomNorm(LayerNorm):
        def __init__(self):
            super().__init__()

    model = _swin(norm_layer=CustomNorm)
    assert model(Tensor(np.ones((1, 3, 8, 8)))).shape == (1, 3)
    assert isinstance(model.norm, CustomNorm)
    for stage in (model.layers[0], model.layers[2]):
        for block in stage:
            assert isinstance(block.norm1, CustomNorm) and isinstance(block.norm2, CustomNorm)


def test_no_unused_layers(lunar):
    model = _swin()
    model(Tensor(np.random.randn(2, 3, 16, 16)))
    assert waiting_layers(model) == []
