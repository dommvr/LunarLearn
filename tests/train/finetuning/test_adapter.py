"""Zero-start bottleneck and preservation of attention metadata."""

import numpy as np
import pytest
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.transformer import FeedForward, MultiHeadAttention
from lunarlearn.train.finetuning import Adapter, add_adapter
from lunarlearn.train.models.nlp import GPT2
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.xfail(strict=True, reason="K-898")
def test_attention_cache(lunar):
    layer = MultiHeadAttention(4, 2)
    x = Tensor(np.random.randn(2, 1, 4))
    _, _, cache = layer(Tensor(np.random.randn(2, 2, 4)), use_cache=True)
    mask = Tensor(np.array([[[[1, 0, 1]]], [[[0, 1, 1]]]]))
    kwargs = dict(mask=mask, cache=cache, use_cache=True)
    expected, weights, (k, v) = layer(x, **kwargs)
    actual, attn, (key, value) = Adapter(layer, 4)(x, **kwargs)
    for result, ref in [(actual, expected), (attn, weights), (key, k), (value, v)]:
        np.testing.assert_array_equal(result.data, ref.data)


@pytest.mark.parametrize("targets", [None, ["feedforward"]])
@pytest.mark.xfail(strict=True, reason="K-981")
def test_targets(lunar, targets):
    model = GPT2(vocab_size=13, d_model=8, n_heads=2, n_layers=1, max_len=6)
    model(Tensor([[1, 2, 3]], dtype=np.int64))
    block = model.transformer.decoderblock[0]
    expected = {block.feedforward}
    if targets is None:
        expected.add(block.self_attn)
    options = {} if targets is None else {"target_modules": targets}
    model = add_adapter(model, 8, **options)
    assert {m.layer for m in model.modules() if isinstance(m, Adapter)} == expected


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.xfail(strict=True, reason="K-898")
def test_bottleneck(lunar, training):
    layer = FeedForward(7, 4, keep_prob=1)
    x = Tensor(np.random.randn(2, 3, 4))
    adapter = Adapter(layer, 4, bottleneck=2, keep_prob=0.5)
    adapter.train() if training else adapter.eval()
    original = layer(x)
    np.testing.assert_array_equal(adapter(x).data, original.data)
    assert adapter.down.W.shape == (2, 4)
    for p in (adapter.up.W, adapter.up.b):
        np.testing.assert_array_equal(p.data, 0)
        p.data[:] = np.random.randn(*p.shape)

    def linear(z, dense):
        return z @ to_torch(dense.W.data).T + to_torch(dense.b.data)

    # The existing parallel branch consumes x, while the skip carries layer(x).
    hidden = F.gelu(linear(to_torch(x), adapter.down), approximate="tanh")
    np.random.seed(42)
    if training:
        hidden *= to_torch(np.random.rand(*hidden.shape) < 0.5) * 2
    np.random.seed(42)
    assert_close_torch(adapter(x), to_torch(original) + linear(hidden, adapter.up))
