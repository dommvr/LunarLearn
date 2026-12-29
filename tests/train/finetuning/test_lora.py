"""Hu et al. (2021). BA has the storage layout of the adapted matrix."""

import numpy as np
import pytest
import torch

from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense, Embedding, LayerNorm
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.nn.transformer import MultiHeadAttention
from lunarlearn.train.finetuning import LoRAParameter, apply_lora
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def test_initialization_and_state(lunar):
    weight = Parameter(np.ones((9, 8)))
    first, second = LoRAParameter(weight), LoRAParameter(weight)
    assert first.A.shape == (8, 8) and first.B.shape == (9, 8)
    assert np.std(first.A.data) > 0 and not np.array_equal(first.A.data, second.A.data)
    np.testing.assert_array_equal(first.B.data, 0)
    first.B.data[:] = np.random.randn(9, 8)
    clone = LoRAParameter(Parameter(np.zeros((9, 8))), alpha=1, keep_prob=0.2)
    clone.load_state_dict(first.state_dict())
    assert clone.keep_prob == 1
    assert_close_torch(clone.to_compute(), weight.data + 2 * first.B.data @ first.A.data)


@pytest.mark.parametrize("rank", [pytest.param(0), -1, pytest.param(4)])
def test_invalid_rank(lunar, rank):
    with pytest.raises(ValueError):
        LoRAParameter(Parameter(np.ones((5, 3))), rank=rank)


def test_parameter_descriptors(lunar):
    w = LoRAParameter(Parameter(np.ones((8, 8))))
    assert w.parameters() == [w.param, w.A, w.B]
    named = dict(w.named_parameters("proj", with_layer=True))
    assert set(named) == {"proj.param", "proj.A", "proj.B"}
    assert w.parameters(with_layer=True) == list(named.values())
    assert [v["param"] for v in named.values()] == w.parameters()


class _Tied(Module):
    def __init__(self):
        super().__init__()
        self.embedding = Embedding(7, 5)
        self.head = Dense(7, bias=False)

    def forward(self, x):
        hidden = self.embedding(x)
        if self.head.W is None:
            self.head.initialize(hidden.shape[1:])
            self.head.W = self.embedding.W
        return self.head(hidden)


@pytest.mark.xfail(strict=True, reason="K-996")
def test_tied_freeze_through_either_owner(ops_backend):
    model = _Tied()
    ids = Tensor([[1, 2, 1]], dtype=np.int64)
    model(ids)
    apply_lora(model, rank=2, alpha=3, target_attributes=["W"])
    w = model.head.W
    w.B.data.fill(0.125)
    assert model.embedding.W is w
    base = to_torch(w.param.data)
    for frozen in (True, False, True):
        model.zero_grad()
        model.embedding.W.param.frozen = frozen
        assert model.head.W.param.frozen is frozen
        base.grad = None
        base.requires_grad_(not frozen)
        a, b = [to_torch(p.data, requires_grad=True) for p in (w.A, w.B)]
        effective = base + 1.5 * (b @ a)
        expected = effective[to_torch(ids)] @ effective.T
        actual = model(ids)
        assert_close_torch(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
        assert_close_torch(w.A.grad, a.grad)
        assert_close_torch(w.B.grad, b.grad)
        if frozen:
            assert w.param.grad is base.grad is None
        else:
            assert_close_torch(w.param.grad, base.grad)


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.xfail(strict=True, reason="K-996")
def test_lora_before_frozen_block(ops_backend, checkpointed):
    from lunarlearn.core.tensor import checkpoint

    projection, block = Dense(3, bias=False), Dense(2)
    projection.initialize((4,))
    block.initialize((3,))
    apply_lora(projection, rank=2, alpha=4, target_attributes=["W"])
    w = projection.W
    w.B.data[:] = ops_backend.xp.asarray(np.random.randn(*w.B.shape))
    block.freeze()
    x = Tensor(np.random.randn(2, 4), requires_grad=True)
    tx, a, b = [to_torch(t.data, requires_grad=True) for t in (x, w.A, w.B)]
    base, matrix, bias = [to_torch(p.data).requires_grad_(False) for p in (w.param, block.W, block.b)]
    expected = tx @ (base + 2 * (b @ a)).T @ matrix.T + bias
    hidden = projection(x)
    actual = checkpoint(block, hidden) if checkpointed else block(hidden)
    assert_close_torch(actual, expected)
    (actual ** 2).sum().backward()
    (expected ** 2).sum().backward()
    for p, ref in ((x, tx), (w.A, a), (w.B, b)):
        assert_close_torch(p.grad, ref.grad)
    assert w.param.grad is block.W.grad is block.b.grad is None


@pytest.mark.parametrize("layout", [
    "dense", "transposed", pytest.param("tied"),
])
def test_sgd(lunar, layout):
    tied = layout == "tied"
    transposed = layout == "transposed"
    model = _Tied() if tied else Dense(7, transpose_weight=transposed, bias=False)
    x = Tensor([[1, 2, 1], [0, 3, 5]], dtype=np.int64) if tied else Tensor(np.random.randn(2, 3, 5))
    initial = model(x).data.copy()
    layer = model.head if tied else model
    base = to_torch(layer.W.data)
    apply_lora(model, rank=2, alpha=5, target_attributes=["W"])
    w = layer.W
    if tied:
        assert model.embedding.W is w
    np.testing.assert_array_equal(model(x).data, initial)
    a, b = [to_torch(p.data, requires_grad=True) for p in (w.A, w.B)]
    optimizer = SGD(0.03)
    probe = Tensor(np.random.randn(*initial.shape))
    for _ in range(5):
        model.zero_grad()
        a.grad = b.grad = None
        effective = base + 2.5 * (b @ a)
        inputs = effective[to_torch(x)] if tied else to_torch(x)
        expected = inputs @ (effective if transposed else effective.T)
        actual = model(x)
        assert_close_torch(actual, expected)
        (actual * probe).sum().backward()
        (expected * to_torch(probe)).sum().backward()
        assert_close_torch(w.A.grad, a.grad)
        assert_close_torch(w.B.grad, b.grad)
        optimizer.step(model.parameters())
        with torch.no_grad():
            a -= 0.03 * a.grad
            b -= 0.03 * b.grad
        assert_close_torch(w.A.data, a)
        assert_close_torch(w.B.data, b)
        assert_close_torch(w.param.data, base)


@pytest.mark.gpu
def test_gpu_dense(lunar, gpu):
    layer = Dense(5, bias=False)
    x = Tensor(np.random.randn(2, 3))
    layer(x)
    apply_lora(layer, rank=1, alpha=3, target_attributes=["W"])
    layer.W.B.data[:] = np.random.randn(5, 1)
    expected = layer(x)
    expected.sum().backward()
    state = layer.state_dict()
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    clone = Dense(5, bias=False)
    inputs = Tensor(x.data.astype(np.float32)).to("gpu")
    clone(inputs)
    apply_lora(clone, rank=1, alpha=3, target_attributes=["W"])
    clone.load_state_dict(state)
    # Checkpoints include gradients. Compare one fresh backward on each device.
    for name in ("A", "B"):
        assert_close_torch(getattr(clone.W, name).grad, getattr(layer.W, name).grad)
    clone.zero_grad()
    actual = clone(inputs)
    assert actual.device == "gpu" and actual.dtype == np.float32
    assert_close_torch(actual, expected)
    actual.sum().backward()
    for name in ("A", "B"):
        grad = getattr(clone.W, name).grad
        assert isinstance(grad, gpu.ndarray)
        assert_close_torch(grad, getattr(layer.W, name).grad)


@pytest.mark.parametrize("transposed", [True, False])
def test_dense_forward(lunar, transposed):
    layer = Dense(3, transpose_weight=transposed, bias=False)
    x = Tensor(np.random.randn(1, 5))
    layer(x)
    apply_lora(layer, rank=3, target_attributes=["W"])
    w = layer.W
    w.B.data[:] = np.random.randn(*w.B.shape)
    matrix = w.to_compute().data
    assert_close_torch(w.forward(x), x.data @ (matrix if transposed else matrix.T))


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("kv", [1, 2])
def test_attention(lunar, bias, kv):
    x = Tensor(np.random.randn(2, 3, 8))
    layer = MultiHeadAttention(8, 2, n_kv_heads=kv, bias=bias)
    layer(x)
    if bias:
        for p in (layer.bq, layer.bk, layer.bv, layer.bo):
            p.data[:] = np.random.randn(*p.shape)
    ref = MultiHeadAttention(8, 2, n_kv_heads=kv, bias=bias)
    ref.load_state_dict(layer.state_dict())
    ref(x)
    apply_lora(layer, rank=2, alpha=3)
    for name in ("Wq", "Wk", "Wv", "Wo"):
        w = getattr(layer, name)
        w.B.data[:] = np.random.randn(*w.B.shape)
        getattr(ref, name).data[:] += 1.5 * w.B.data @ w.A.data
    actual = layer(x, use_cache=True)
    expected = ref(x, use_cache=True)
    for left, right in zip((*actual[:2], *actual[2]), (*expected[:2], *expected[2]), strict=True):
        assert_close_torch(left, right)
    for w in (layer.Wq, layer.Wk, layer.Wv, layer.Wo):
        assert_close_torch(w.forward(x), x.data @ w.to_compute().data)


@pytest.mark.parametrize("training", [pytest.param(False), True])
def test_branch_dropout(lunar, training):
    layer = MultiHeadAttention(4, 2)
    x = Tensor(np.random.randn(2, 3, 4))
    layer(x)
    apply_lora(layer, rank=2, alpha=2, keep_prob=0.5)
    w = layer.Wq
    w.B.data[:] = w.A.data.T
    layer.train() if training else layer.eval()
    np.random.seed(42)
    branch = x.data * (np.random.rand(*x.shape) < 0.5) * 2 if training else x.data
    np.random.seed(42)
    expected = x.data @ w.param.data + branch @ w.B.data @ w.A.data
    assert_close_torch(w.forward(x), expected)


@pytest.mark.parametrize("transposed", [True, False])
def test_dense_dropout(lunar, transposed):
    layer = Dense(3, transpose_weight=transposed, bias=False)
    x = Tensor(np.random.randn(2, 4))
    layer(x)
    apply_lora(layer, rank=2, alpha=2, target_attributes=["W"], keep_prob=0.5)
    w = layer.W
    w.B.data[:] = np.random.randn(*w.B.shape)
    layer.eval()
    effective = w.to_compute().data
    assert_close_torch(layer(x), x.data @ (effective if transposed else effective.T))
    layer.train()
    np.random.seed(42)
    branch = x.data * (np.random.rand(*x.shape) < 0.5) * 2
    np.random.seed(42)
    base, delta = w.param.data, w.B.data @ w.A.data
    expected = x.data @ (base if transposed else base.T) + branch @ (delta if transposed else delta.T)
    assert_close_torch(layer(x), expected)


@pytest.mark.slow
def test_transfer(lunar):
    # Rotate a linear decision boundary. A rank-one correction suffices.
    # The held-out examples are disjoint from both training sets.
    # Data seeds 42/43/44: LoRA/full = 1.000, 0.986, 1.004 (required >= 0.95).
    rng = np.random.default_rng(42)
    data = rng.standard_normal((1024, 32))
    x, validation = Tensor(data[:512]), Tensor(data[512:])
    task_a = (data[:, 0] > 0).astype(np.int64)
    task_b = (data[:, 1] > 0).astype(np.int64)

    def fit(model, labels):
        optimizer = Adam(0.05)
        target = Tensor(labels[:512], dtype=np.int64)
        for _ in range(120):
            model.zero_grad()
            CrossEntropy()(model(x), target).backward()
            optimizer.step(model.parameters())

    def accuracy(model, labels):
        return np.mean(model(validation).data.argmax(axis=1) == labels[512:])

    class Classifier(Module):
        def __init__(self):
            super().__init__()
            self.features = Dense(32)
            self.head = Dense(2)

        def forward(self, inputs):
            return self.head(self.features(inputs))

    model = Classifier()
    fit(model, task_a)
    assert accuracy(model, task_a) > 0.9 and accuracy(model, task_b) < 0.65
    full = Classifier()
    full.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(full(x).data, model(x).data)
    fit(full, task_b)
    baseline = accuracy(full, task_b)
    assert baseline > 0.9
    base = {p: p.data.copy() for p in model.parameters()}
    apply_lora(model, rank=1, alpha=2, target_attributes=["W"])
    learned = sum(p.data.size for p in model.parameters() if not p.frozen and p.requires_grad)
    assert 0 < learned <= 0.15 * sum(p.data.size for p in base)
    fit(model, task_b)
    for p, original in base.items():
        np.testing.assert_array_equal(p.data, original)
    assert accuracy(model, task_b) >= 0.95 * baseline


@pytest.mark.parametrize("keep_prob", [0, -0.5, 1.5])
def test_invalid_keep_prob(lunar, keep_prob):
    with pytest.raises(ValueError, match="keep_prob"):
        LoRAParameter(Parameter(np.ones((5, 3))), rank=2, keep_prob=keep_prob)


@pytest.mark.parametrize("transposed", [True, False])
def test_weight_norm(lunar, transposed):
    # Weight normalization divides W + (alpha/r) BA by its norm, so the
    # branch has no separate input that dropout could act on (D-244).
    x = Tensor(np.random.randn(2, 4))
    layer = Dense(3, transpose_weight=transposed, weight_norm=True, bias=False)
    layer(x)
    base = layer.W
    with pytest.raises(ValueError, match="weight_norm"):
        apply_lora(layer, rank=2, target_attributes=["W"], keep_prob=0.5)
    assert layer.W is base and not base.frozen
    # A factor attached by hand is rejected in the forward pass.
    layer.W = LoRAParameter(base, rank=2, keep_prob=0.5)
    layer.W._layer = layer
    with pytest.raises(ValueError, match="weight_norm"):
        layer(x)
    layer.W = base
    # Without branch dropout the normalized sum is used in both modes.
    apply_lora(layer, rank=2, alpha=3, target_attributes=["W"])
    w = layer.W
    w.B.data[:] = np.random.randn(*w.B.shape)
    effective = w.param.data + 1.5 * w.B.data @ w.A.data
    effective = effective / np.linalg.norm(effective, axis=0 if transposed else 1, keepdims=True)
    expected = x.data @ (effective if transposed else effective.T)
    for mode in (layer.train, layer.eval):
        mode()
        assert_close_torch(layer(x), expected)


def test_vector_rejected(lunar):
    with pytest.raises(ValueError):
        LoRAParameter(Parameter(np.ones(8)), rank=2)


def test_no_matching_matrix(lunar):
    norm = LayerNorm()
    norm(Tensor(np.ones((2, 8))))
    names = ["W", "b"]
    with pytest.raises(ValueError) as error:
        apply_lora(norm, rank=2, target_attributes=names)
    assert str(names) in str(error.value)
