"""Lester et al. (2021), section 2: concatenate [P; X] before position encoding."""

from inspect import signature

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Embedding
from lunarlearn.train.finetuning import PromptEmbedding, add_prompt
from lunarlearn.train.models.nlp import BERT, GPT2, LLaMA
from lunarlearn.train.models.vision.deit import DeiT
from tests.helpers import assert_close_torch


@pytest.mark.parametrize("batch,length", [(1, 1), (3, 4)])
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


@pytest.mark.parametrize("distilled", [False, True])
def test_vision_prompt_follows_special_tokens(lunar, distilled):
    # Jia et al. (2022), VPT-shallow: [CLS, (DIST,) P, patches]. The image
    # tokens keep their own positions, so removing the prompt rows from the
    # encoder input gives the input of the original model.
    model = DeiT(img_size=8, patch_size=4, n_classes=5, d_model=8, n_heads=2, n_layers=1,
                 distillation=distilled)
    x = Tensor(np.random.randn(2, 3, 8, 8))
    model.eval()
    model(x)
    tokens = model.vit.cls_encoding(model.vit.patch_emb(x))
    original = model.vit.pos_encoding(tokens).data.copy()
    model = add_prompt(model, 3, 8)
    out = model.vit.pos_encoding(tokens).data
    prompt = [p for name, p in model.named_parameters() if name.split(".")[-1] == "emb"][0].data
    special = 2 if distilled else 1
    assert out.shape == (2, original.shape[1] + 3, 8)
    np.testing.assert_array_equal(out[:, :special], original[:, :special])
    np.testing.assert_array_equal(out[:, special:special + 3], np.broadcast_to(prompt, (2, 3, 8)))
    np.testing.assert_array_equal(out[:, special + 3:], original[:, special:])


def test_cached_decoding_keeps_prompt(lunar):
    # The prefix enters the keys and values of the first cached call. Later
    # calls pass only new tokens, so the last logits equal one full pass.
    model = GPT2(vocab_size=13, d_model=8, n_heads=2, n_layers=2, max_len=8, keep_prob=1)
    ids = np.array([[1, 2, 3], [4, 5, 6]])
    model(Tensor(ids, dtype=np.int64))
    model = add_prompt(model, 2, 8)
    model.eval()
    full = model(Tensor(np.column_stack((ids, [7, 8])), dtype=np.int64))
    first, _, cache = model(Tensor(ids, dtype=np.int64), use_cache=True)
    assert first.shape == (2, 5, 13)
    step, _, _ = model(Tensor(np.array([[7], [8]]), dtype=np.int64), cache=cache, use_cache=True)
    assert step.shape == (2, 1, 13)
    assert_close_torch(step[:, -1], full.data[:, -1])


@pytest.fixture(params=[GPT2, LLaMA])
def prompted(lunar, request):
    options = dict(n_kv_heads=2, ff_dim=16) if request.param is LLaMA else {}
    model = request.param(vocab_size=13, d_model=8, n_heads=4, n_layers=1, max_len=8, keep_prob=1, **options)
    ids = Tensor([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    model.eval()
    model(ids)
    return add_prompt(model, 2, 8), ids


@pytest.mark.xfail(strict=True, reason="K-983")
def test_prompt_generate(prompted):
    model, ids = prompted
    assert signature(model.generate) == signature(model.model.generate)
    prompt = model.model.transformer.enc_embedding.emb
    results = []
    for sign in (1, -1):
        prompt.data[:] = sign * np.arange(16).reshape(2, 8)
        tokens = ids.data
        for _ in range(3):
            logits = model(Tensor(tokens, dtype=np.int64))
            tokens = np.column_stack((tokens, logits.data[:, -1].argmax(axis=1)))
        results.append(tokens)
        for cached in (True, False):
            out = model.generate(ids, max_new_tokens=3, use_cache=cached)
            assert out.dtype == np.int64
            np.testing.assert_array_equal(out.data, tokens)
    assert not np.array_equal(*results)


@pytest.mark.xfail(strict=True, reason="K-983")
def test_prompt_limit(prompted):
    model, ids = prompted
    with pytest.raises(ValueError, match="max_len"):
        model.generate(ids, max_new_tokens=4)


@pytest.mark.parametrize("generate", [True, False])
@pytest.mark.xfail(strict=True, reason="K-983")
def test_bypass_prompt(prompted, generate):
    model, ids = prompted
    with pytest.raises(RuntimeError, match="add_prompt"):
        if generate:
            model.model.generate(ids, max_new_tokens=1)
        else:
            model.model(ids)
