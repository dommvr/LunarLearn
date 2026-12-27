"""Lester et al. (2021), section 2: concatenate [P; X] before position encoding."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Embedding
from lunarlearn.train.finetuning import PromptEmbedding, add_prompt
from lunarlearn.train.models.nlp import BERT, GPT2
from tests.helpers import assert_close_torch


@pytest.mark.parametrize("batch,length", [(1, 1), (3, 4)])
@pytest.mark.xfail(strict=True, reason="K-898")
def test_prefix_and_gradient(lunar, batch, length):
    ids = Tensor(np.arange(batch * length).reshape(batch, length), dtype=np.int64)
    layer = Embedding(13, 5)
    original = layer(ids).data.copy()
    wrap = PromptEmbedding(layer, 2, 5)
    out = wrap(ids)
    assert out.shape == (batch, 2 + length, 5)
    np.testing.assert_array_equal(out.data[:, :2], np.broadcast_to(wrap.emb.data, (batch, 2, 5)))
    np.testing.assert_array_equal(out.data[:, 2:], original)
    probe = Tensor(np.random.randn(*out.shape))
    (out * probe).sum().backward()
    assert_close_torch(wrap.emb.grad, probe.data[:, :2].sum(axis=0))


@pytest.mark.parametrize("decoder", [True, False])
@pytest.mark.xfail(strict=True, reason="K-898")
def test_positions_and_masks(lunar, decoder):
    sizes = dict(vocab_size=13, d_model=8, n_heads=2, n_layers=1, max_len=6, keep_prob=1)
    model = GPT2(**sizes) if decoder else BERT(**sizes, use_nsp_head=False)
    model.eval()
    ids = np.array([[1, 0, 2, 3], [4, 5, 0, 6]])
    x = Tensor(ids, dtype=np.int64)
    model(x)
    # Choose real embedding rows as prompts. Ordinary tokens at those positions
    # then give an independent reference including padding and causal masking.
    prefixed = Tensor(np.column_stack(([11, 11], [12, 12], ids)), dtype=np.int64)
    expected = model(prefixed, pad_idx=0).data.copy()
    prompt = model.transformer.enc_embedding.W.data[[11, 12]].copy()
    model = add_prompt(model, 2, 8)
    model.eval()
    parameter, = [p for name, p in model.named_parameters() if name.split(".")[-1] == "emb"]
    parameter.data[:] = prompt
    actual = model(x, pad_idx=0)
    assert actual.shape == (2, 6, 13)
    assert_close_torch(actual, expected)
