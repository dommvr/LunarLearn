"""Keep masks for batched keys and autoregressive queries."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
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
    pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="K-413")]),
], indirect=True)
def test_no_padding(ops_backend):
    seq = Tensor([[0, 1, 2]], dtype=ops_backend.xp.int64)
    mask = make_pad_mask(seq, pad_idx=None)
    if mask is not None:
        assert_close_torch(mask, np.ones((1, 1, 1, 3)))
    assert_close_torch(merge_masks(mask, make_causal_mask(3)), np.tri(3)[None, None])
