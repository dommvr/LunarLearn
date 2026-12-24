"""Keep masks for batched keys and autoregressive queries."""

from itertools import product

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import (
    CausalScaledDotProductAttention,
    FlashAttentionLike,
    LocalAttention,
    ScaledDotProductAttention,
)
from lunarlearn.nn.transformer.utils.masks import make_causal_mask, make_pad_mask, merge_masks
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch


@pytest.mark.parametrize("length", [1, 4])
def test_keep_masks(ops_backend, length):
    ids = np.array([[0, 3, 0, 1], [1, 2, 0, 0]])[:, :length]
    seq = Tensor(ids, dtype=ops_backend.xp.int64)
    pad = make_pad_mask(seq)
    causal = make_causal_mask(length)
    valid = (ids != 0)[:, None, None, :]
    past = np.tri(length, dtype=bool)[None, None]
    assert_close_torch(pad, valid.astype(float))
    assert_close_torch(causal, past.astype(float))
    assert_close_torch(merge_masks(pad, causal), (valid & past).astype(float))
    assert_close_torch(merge_masks(pad), pad)
    assert_close_torch(merge_masks(causal_mask=causal), causal)
    assert merge_masks() is None


@pytest.mark.parametrize("ops_backend", [
    "cpu",
    pytest.param("gpu", marks=[pytest.mark.gpu]),
], indirect=True)
def test_no_padding(ops_backend):
    seq = Tensor([[0, 1, 2]], dtype=ops_backend.xp.int64)
    mask = make_pad_mask(seq, pad_idx=None)
    if mask is not None:
        assert_close_torch(mask, np.ones((1, 1, 1, 3)))
    assert_close_torch(merge_masks(mask, make_causal_mask(3)), np.tri(3)[None, None])


# F4.10b: a mask kept from an earlier call must never serve another length, dtype or device.
@pytest.mark.parametrize("devices", [
    pytest.param(("cpu",), id="cpu"),
    pytest.param(("cpu", "gpu"), id="cpu-gpu", marks=pytest.mark.gpu),
])
def test_causal_mask_does_not_depend_on_earlier_calls(lunar, devices, request):
    from lunarlearn.core.backend import backend

    if "gpu" in devices:
        request.getfixturevalue("gpu")
    cases = list(product((3, 5), ("float32", "float64"), devices))
    # The second pass repeats every case after all the others.
    for length, dtype, device in cases + cases:
        if device == "gpu":
            lunar.use_gpu(warmup=False)
        else:
            lunar.use_cpu()
        lunar.set_dtype(dtype)
        mask = make_causal_mask(length)
        assert backend.device_of(mask) == device
        assert mask.dtype == np.dtype(dtype)
        assert_close_torch(mask, np.tri(length, dtype=dtype)[None, None], rtol=0, atol=0)


@pytest.mark.parametrize("padding", [None, 0], ids=["no-padding", "padding"])
@pytest.mark.parametrize("attention", [
    ScaledDotProductAttention, CausalScaledDotProductAttention, FlashAttentionLike, LocalAttention,
])
def test_model_passes_leave_mask_and_rotation_intact(ops_backend, attention, padding):
    model = Transformer(d_model=8, n_heads=2, vocab_size=11, max_len=6, pos_mode="rotary", n_dec_layers=1,
                        ff_dim=12, decoder_only=True, attention=attention, padding_idx=padding)
    tokens = Tensor([[3, 5, 7, 1, 2], [4, 1, 9, 0, 0]], dtype=ops_backend.xp.int64)
    first = model(tokens)[0]
    first.sum().backward()
    _, _, cache = model(tokens[:, :2], use_cache=True)
    model(tokens[:, 2:], cache=cache, use_cache=True)
    assert_close_torch(make_causal_mask(5), np.tri(5)[None, None], rtol=0, atol=0)
    # Unchanged weights must repeat the first result.
    assert_close_torch(model(tokens)[0], first, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("table", ["mask", "rotation"])
def test_cached_arrays_are_shared_bounded_and_read_only(lunar, monkeypatch, table):
    from lunarlearn.core.backend import backend
    from lunarlearn.nn.transformer.utils import masks, positional_encoding

    cached = masks._causal_mask if table == "mask" else positional_encoding._rotary_angles
    limit = cached.cache_info().maxsize
    assert limit is not None and limit <= 16

    def build(length):
        if table == "mask":
            return make_causal_mask(length)
        seen = []
        # Record what the rotation reads instead of recomputing the key here.
        monkeypatch.setattr(positional_encoding, "_rotary_angles", lambda *key: seen.append(cached(*key)) or seen[-1])
        positional_encoding.apply_rope(*[Tensor(np.ones((1, 1, length, 4)))] * 2)
        assert seen[0] is seen[1]
        return seen[0][0]

    first = build(3)
    assert build(3) is first
    with pytest.raises(ValueError, match="read-only"):
        first[...] = 0
    for length in range(1, 2 * limit + 1):
        build(length)
        assert cached.cache_info().currsize <= limit

    # Another CUDA device needs its own array, also with a single GPU in the test machine.
    kept = build(3)
    monkeypatch.setattr(backend, "_device_id", lambda module: 1)
    assert build(3) is not kept
