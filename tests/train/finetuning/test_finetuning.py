"""Integration contracts for parameter-efficient training (D-126, D-203)."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense, Embedding
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.transformer import FeedForward
from lunarlearn.train import Trainer
from lunarlearn.train.finetuning import Adapter, LoRAParameter, add_adapter, add_prompt, apply_bitfit, apply_lora
from lunarlearn.train.models.nlp import BERT, GPT2, LLaMA
from lunarlearn.train.models.vision import ResNet18
from lunarlearn.train.models.vision.vit_b16 import VIT_B16
from tests.helpers import assert_close_torch


class _MLP(Module):
    """Token-wise MLP with an embedding so all four methods have a target."""

    def __init__(self):
        super().__init__()
        self.embedding = Embedding(13, 8)
        self.feedforward = FeedForward(12, 8, keep_prob=1)
        self.head = Dense(13)

    def forward(self, x):
        return self.head(self.feedforward(self.embedding(x)))


def _build(kind):
    if kind == "vit":
        return VIT_B16(img_size=8, patch_size=4, n_classes=13, d_model=8, n_heads=2, n_layers=1)
    if kind == "resnet":
        return ResNet18(num_classes=13, stem=True)
    if kind == "llama":
        return LLaMA(vocab_size=13, d_model=8, n_heads=4, n_kv_heads=2, n_layers=1, ff_dim=16, max_len=10)
    if kind == "mlp":
        return _MLP()
    sizes = dict(vocab_size=13, d_model=8, n_heads=2, n_layers=1, max_len=10, keep_prob=1)
    return GPT2(**sizes) if kind == "gpt" else BERT(**sizes, use_nsp_head=False)


def _input(kind):
    if kind == "resnet":
        return Tensor(np.random.randn(1, 3, 32, 32))
    if kind == "vit":
        return Tensor(np.random.randn(2, 3, 8, 8))
    return Tensor([[1, 2, 3], [4, 5, 6]], dtype=backend.xp.int64)


def _apply(model, method):
    if method == "lora":
        options = {"target_attributes": ["W"]} if isinstance(model, _MLP) else {}
        return apply_lora(model, rank=2, alpha=3, keep_prob=1 if options else 0.75, **options)
    if method == "bitfit":
        return apply_bitfit(model)
    if method == "adapter":
        return add_adapter(model, 8, bottleneck=3, keep_prob=0.8)
    return add_prompt(model, 2, 8)


KINDS = ["mlp", "gpt", "bert", "vit"]
METHODS = ["lora", "bitfit", "adapter", "prompt"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", ["lora", "bitfit"])
def test_initial_identity(lunar, kind, method):
    model, x = _build(kind), _input(kind)
    model.eval()
    expected = model(x).data.copy()
    adapted = _apply(model, method)
    np.testing.assert_array_equal(adapted(x).data, expected)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", METHODS)
def test_lazy(lunar, kind, method):
    model = _build(kind)
    with pytest.raises(RuntimeError, match="(?i)forward"):
        _apply(model, method)


@pytest.mark.parametrize("method,kind", [
    pytest.param("lora", "mlp"),
    pytest.param("lora", "gpt"),
    pytest.param("lora", "bert"),
    pytest.param("lora", "vit"),
    pytest.param("bitfit", "mlp"),
    pytest.param("bitfit", "gpt"),
    pytest.param("bitfit", "bert"),
    pytest.param("bitfit", "vit"),
    pytest.param("adapter", "mlp"),
    pytest.param("adapter", "gpt"),
    pytest.param("adapter", "bert"),
    pytest.param("adapter", "vit"),
    pytest.param("prompt", "mlp"),
    pytest.param("prompt", "gpt"),
    pytest.param("prompt", "bert"),
    pytest.param("prompt", "vit"),
])
def test_duplicate(lunar, kind, method):
    model = _build(kind)
    x = _input(kind)
    model(x)
    model = _apply(model, method)
    model(x)
    with pytest.raises(ValueError):
        _apply(model, method)


@pytest.mark.parametrize("method", ["lora", "adapter"])
def test_missing_targets(lunar, method):
    model = _build("gpt")
    model(_input("gpt"))
    missing = ["absent_a", "absent_b"]
    with pytest.raises(ValueError) as error:
        if method == "lora":
            apply_lora(model, target_attributes=missing)
        else:
            add_adapter(model, 8, target_modules=missing)
    assert all(name in str(error.value) for name in missing)


def _trainable(model, method, kind):
    named = model.named_parameters()
    params = dict(named)
    assert len(named) == len(params) == len(set(params.values()))
    assert [entry["param"] for entry in model.parameters(with_layer=True)] == list(params.values())
    if method == "adapter":
        adapters = [m for m in model.modules() if isinstance(m, Adapter)]
        assert len(adapters) == (1 if kind == "mlp" else 2)
        return {p for m in adapters for layer in (m.down, m.up) for p in layer.parameters()}
    if method == "bitfit":
        return {p for n, p in named if n.split(".")[-1] in {"b", "bq", "bk", "bv", "bo"}}
    if method == "prompt":
        prompts = [p for n, p in named if n.split(".")[-1] == "emb"]
        assert len(prompts) == 1 and prompts[0].shape == (2, 8)
        return set(prompts)
    factors = {p for n, p in named if n.split(".")[-1] in {"A", "B"}}
    # MLP: embedding, two feed-forward matrices and head. Transformers: Q, K, V, O.
    assert len(factors) == 8
    return factors


@pytest.mark.parametrize("method,kind", [
    pytest.param("lora", "mlp"),
    pytest.param("lora", "gpt"),
    pytest.param("lora", "bert"),
    pytest.param("lora", "vit"),
    pytest.param("bitfit", "mlp"),
    pytest.param("bitfit", "gpt"),
    pytest.param("bitfit", "bert"),
    pytest.param("bitfit", "vit"),
    pytest.param("adapter", "mlp"),
    pytest.param("adapter", "gpt"),
    pytest.param("adapter", "bert"),
    pytest.param("adapter", "vit"),
    pytest.param("prompt", "mlp"),
    pytest.param("prompt", "gpt"),
    pytest.param("prompt", "bert"),
    pytest.param("prompt", "vit"),
])
def test_adam_and_restore(lunar, kind, method):
    model, x = _build(kind), _input(kind)
    model.eval()
    original = model(x).data.copy()
    base = {p: p.data.copy() for p in model.parameters()}
    model = _apply(model, method)
    model.eval()
    y = model(x)
    if method != "prompt":
        np.testing.assert_array_equal(y.data, original)
    else:
        assert y.shape == ((2, 13) if kind == "vit" else (2, 5, 13))
    active = _trainable(model, method, kind)
    assert active and set(model.parameters()) == set(base) | active
    before = {p: p.data.copy() for p in active}
    optimizer = Adam(0.01)
    optimizer.enable_weight_decay = True
    optimizer.weight_decay = 0.1
    trainer = Trainer(model, optimizer, CrossEntropy())
    labels = Tensor(np.arange(np.prod(y.shape[:-1])).reshape(y.shape[:-1]), dtype=np.int64)
    trainer.train([(x, labels)] * 5, train_amp=False)
    assert trainer.trained_steps == 5
    for p in base.keys() - active:
        np.testing.assert_array_equal(p.data, base[p])
    assert set(optimizer.state) == active
    assert any(not np.array_equal(p.data, before[p]) for p in active)
    for name, p in model.named_parameters():
        assert p.requires_grad and p.frozen == (p not in active), name

    model.eval()
    expected = model(x).data.copy()
    clone = _build(kind)
    clone(x)
    clone = _apply(clone, method)
    clone.load_state_dict(model.state_dict())
    clone.eval()
    np.testing.assert_array_equal(clone(x).data, expected)
    restored = dict(clone.named_parameters())
    assert restored.keys() == dict(model.named_parameters()).keys()
    for name, p in model.named_parameters():
        np.testing.assert_array_equal(restored[name].data, p.data)
        assert restored[name].frozen == p.frozen


@pytest.mark.gpu
@pytest.mark.parametrize("method", [
    pytest.param("lora"),
    pytest.param("bitfit"),
    pytest.param("adapter"),
    pytest.param("prompt"),
])
def test_gpu_restore(lunar, gpu, method):
    model, x = _build("gpt"), _input("gpt")
    model(x)
    model = _apply(model, method)
    model.eval()
    model(x)
    for p in _trainable(model, method, "gpt"):
        p.data[...] = np.random.randn(*p.shape) * 0.1
    expected = model(x)
    state = model.state_dict()
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    clone, ids = _build("gpt"), _input("gpt")
    clone(ids)
    clone = _apply(clone, method)
    clone.load_state_dict(state)
    clone.eval()
    out = clone(ids)
    assert out.device == "gpu" and out.dtype == np.float32
    assert_close_torch(out, expected, rtol=1e-4, atol=1e-5)
    (out ** 2).sum().backward()
    for p in _trainable(clone, method, "gpt"):
        assert isinstance(p.grad, gpu.ndarray) and gpu.isfinite(p.grad).all()


@pytest.mark.parametrize("method", METHODS)
def test_partly_lazy(lunar, method):
    # D-203 (4): one layer still waiting for its first forward is enough.
    # Its weights would appear only later, outside the frozen set.
    model = _MLP()
    model.embedding(_input("mlp"))
    assert model.named_parameters()
    with pytest.raises(RuntimeError, match="(?i)forward"):
        _apply(model, method)
    assert not any(p.frozen for p in model.parameters())


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_mode_is_kept(lunar, method, training):
    # New layers take over the mode of the model, so dropout of an adapter
    # or of a LoRA branch stays off after installing it into an eval model.
    model, x = _build("gpt"), _input("gpt")
    model(x)
    model.train() if training else model.eval()
    model = _apply(model, method)
    assert {m.training for m in model.modules()} == {training}


@pytest.mark.parametrize("kind", ["gpt", "llama", "bert", "vit", "resnet"])
@pytest.mark.xfail(strict=True, reason="K-982")
def test_lora_matrix_weights(lunar, kind):
    model, x = _build(kind), _input(kind)
    model.eval()
    expected = model(x).data.copy()
    named = model.named_parameters()
    base = {p: p.data.copy() for _, p in named}
    matrices = {p for name, p in named if name.split(".")[-1] == "W" and len(p.shape) == 2}
    owners = [(m, m.W) for m in model.modules() if getattr(m, "W", None) in base]
    apply_lora(model, rank=2, target_attributes=["W"])
    adapted = {}
    for module, weight in owners:
        if weight in matrices:
            assert isinstance(module.W, LoRAParameter) and module.W.param is weight
            assert adapted.setdefault(weight, module.W) is module.W
        else:
            assert module.W is weight
    assert matrices and adapted.keys() == matrices
    factors = {p for w in adapted.values() for p in (w.A, w.B)}
    assert len(factors) == 2 * len(matrices)
    assert set(model.parameters()) == base.keys() | factors
    assert {p for p in model.parameters() if not p.frozen} == factors
    y = model(x)
    np.testing.assert_array_equal(y.data, expected)
    before = {p: p.data.copy() for p in factors}
    (y * Tensor(np.random.randn(*y.shape))).sum().backward()
    # B starts at zero, so only weight decay can move A on the first step.
    optimizer = Adam(0.01)
    optimizer.enable_weight_decay = True
    optimizer.weight_decay = 0.1
    optimizer.step(model.parameters())
    assert set(optimizer.state) == factors
    for p, original in base.items():
        np.testing.assert_array_equal(p.data, original)
    for p, original in before.items():
        assert not np.array_equal(p.data, original)
