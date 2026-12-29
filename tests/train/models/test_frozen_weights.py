"""Every weight of a layer family leaves the graph when frozen, as with requires_grad_(False) in torch."""

from functools import partial

import pytest

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import (
    GRU, LSTM, RNN, BatchNorm2D, ClassEncoding, Conv2D, Conv2DTranspose, Dense, Embedding, GroupNorm, InstanceNorm,
    LayerNorm, PositionalEncoding, RMSNorm,
)
from lunarlearn.nn.transformer import MultiHeadAttention
from lunarlearn.nn.transformer.attention.window_attention import WindowAttention
from lunarlearn.train.finetuning import add_adapter, add_prompt, apply_bitfit, apply_lora
from lunarlearn.train.models.nlp import GPT2
from lunarlearn.train.models.vision.convnext import ConvNeXtBlock
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch
from tests.train.models.test_hybrid import paired
from tests.train.models.zoo_checks import backward, image, tokens

_MAPS, _SEQUENCE = partial(image, 3, 4, 5, 5), partial(image, 3, 4, 8)
_FAMILIES = {
    "dense": (partial(Dense, 3), partial(image, 3, 4)),
    "conv": (partial(Conv2D, 2, 3), _MAPS),
    "conv-transpose": (partial(Conv2DTranspose, 2, 3), _MAPS),
    "batchnorm": (BatchNorm2D, _MAPS),
    "groupnorm": (partial(GroupNorm, 2), _MAPS),
    "instancenorm": (partial(InstanceNorm, 2), _MAPS),
    "layernorm": (LayerNorm, _SEQUENCE),
    "rmsnorm": (partial(RMSNorm, (8,)), _SEQUENCE),
    "embedding": (partial(Embedding, 7, 5), partial(tokens, 3, 4, 7)),
    "positions": (partial(PositionalEncoding, 8, 6, mode="learnable"), _SEQUENCE),
    "class-tokens": (partial(ClassEncoding, distillation=True), _SEQUENCE),
    "rnn": (partial(RNN, 3), _SEQUENCE),
    "lstm": (partial(LSTM, 3), _SEQUENCE),
    "gru": (partial(GRU, 3), _SEQUENCE),
    "attention": (partial(MultiHeadAttention, 8, 2, bias=True, pos_mode="relative", max_len=4), _SEQUENCE),
    "window": (partial(WindowAttention, 8, 2, window_size=2), _SEQUENCE),
    "convnext": (partial(ConvNeXtBlock, 4, layer_scale_init_value=0.5), _MAPS),
    "clip": (paired, partial(image, 4, 2, 6)),
}


class _First:
    """Return only the output tensor of layers that also return attention or states."""

    def __init__(self, layer):
        self.layer = layer
        self.train, self.zero_grad = layer.train, layer.zero_grad

    def __call__(self, x):
        out = self.layer(x)
        return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("family", _FAMILIES)
def test_only_the_trained_weight_is_tracked(ops_backend, family):
    build, sample = _FAMILIES[family]
    layer, x = build(), sample()
    model = _First(layer)
    backward(model, x)
    named = layer.named_parameters()
    expected = {name: p.grad.copy() for name, p in named}

    layer.freeze()
    layer.zero_grad()
    assert not model(x).requires_grad
    for name, p in named:
        p.frozen = False
        backward(model, x)
        assert [other for other, q in named if q.grad is not None] == [name]
        # The projection is fixed, so freezing the rest must not change this gradient.
        assert_close_torch(p.grad, expected[name])
        assert backend.device_of(p.grad) == ops_backend.get_device()
        p.frozen = True


@pytest.mark.parametrize("wrap", [
    pytest.param(partial(apply_lora, rank=2), id="lora"),
    pytest.param(apply_bitfit, id="bitfit"),
    pytest.param(partial(add_adapter, d_model=8, bottleneck=3), id="adapter"),
    pytest.param(partial(add_prompt, n_tokens=2, d_model=8), id="prompt"),
])
def test_finetuning_keeps_the_base_out_of_the_graph(ops_backend, wrap):
    ids = tokens(3, 4, 7)
    model = GPT2(vocab_size=7, d_model=8, n_heads=2, n_layers=1, max_len=8, keep_prob=1.0)
    model(ids)
    model = wrap(model)
    backward(model, ids)
    named = model.named_parameters()
    trained = {name for name, p in named if not p.frozen}
    assert 0 < len(trained) < len(named)
    assert {name for name, p in named if p.grad is not None} == trained
