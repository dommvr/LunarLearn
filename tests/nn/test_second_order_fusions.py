"""Second derivatives across fused attention, rotary positions and gated projections."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, autograd
from lunarlearn.nn.activations.activations import swish
from lunarlearn.nn.transformer import EncoderBlock
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.feedforward import _swiglu
from tests.helpers import assert_close_torch, to_torch
from tests.nn.test_second_order_models import _check_hvp, _reference_inputs

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("precision", ["float64", "float32", "amp"])
def test_masked_score_derivatives(lunar, gpu, precision):
    lunar.use_gpu(warmup=False)
    mixed = precision == "amp"
    lunar.set_dtype("float32" if mixed else precision)
    lunar.set_mixed_precision(mixed)
    # Broadcast the product over masks. One row has no keys, so both
    # derivatives of its zero attention weights must vanish.
    keep = np.tri(3, 4, dtype=bool)[None, None, :, :].repeat(2, axis=0)
    keep[1, 0, 2] = False
    rng = np.random.default_rng(23)
    values = rng.normal(size=(1, 2, 3, 4)).astype("float16" if mixed else precision)
    direction = rng.normal(size=values.shape).astype(values.dtype)
    ref = to_torch(values.astype("float64"), requires_grad=True)
    mask = torch.from_numpy(keep)
    logits = (ref * 0.5).masked_fill(~mask, -torch.inf)
    target = logits.masked_fill(~mask.any(-1, keepdim=True), 0).softmax(-1) * mask
    first, = torch.autograd.grad(target.square().sum(), ref, create_graph=True)
    second, = torch.autograd.grad(first, ref, to_torch(direction.astype("float64")))

    def run(enabled):
        x = Tensor(values, dtype=values.dtype, requires_grad=True)
        activations, gradients = [], []
        if enabled:
            x.register_activation_hook(activations.append)
            x.register_grad_hook(gradients.append)
        with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
            y = ScaledDotProductAttention()._scores(x, 0.5, gpu.asarray(keep), None)
        with lunar.custom_kernels(not enabled):
            g, = autograd.grad((y * y).sum(), x, create_graph=True)
            h, = autograd.grad(g, x, gpu.asarray(direction))
        if enabled:
            assert y.grad_fn == "attention_scores"
            assert len(activations) == 1 and activations[0] is y
            assert len(gradients) == 2  # once per reverse pass, never during replay
        return y, g, h

    # The half path rounds both the weights and the incoming gradient.
    tol = dict(rtol=5e-3, atol=2 ** -10) if mixed else {}
    for fused, plain, expected in zip(run(True), run(False), (target, first, second), strict=True):
        assert_close_torch(fused, plain, **tol)
        assert_close_torch(fused, expected, **tol)


def test_rotary_swiglu_block_hvp(lunar, gpu):
    lunar.use_gpu(warmup=False)
    x = Tensor(np.random.default_rng(42).normal(size=(2, 3, 8)), requires_grad=True)
    block = EncoderBlock(8, 2, pos_mode="rotary", ff_layer1_nodes=7, ff_layer2_nodes=8,
                         ff_activation="swiglu", norm_position="pre")
    with lunar.custom_kernels(True):
        out, _ = block(x)
    nodes = {t.grad_fn for t in out._topological_order() if callable(t._tensor_rules)}
    assert {"rotary", "attention_scores", "swiglu"} <= nodes
    _check_rotary_block(x, block, out)
    with lunar.custom_kernels(False):
        plain, _ = block(x)
        _check_rotary_block(x, block, plain)


def _check_rotary_block(x, block, out):
    xs, txs, refs = _reference_inputs(x, (block,))
    attn, ff = block.mhattention, block.feedforward
    z = F.layer_norm(txs[0], (8,), refs[block.norm1.W], refs[block.norm1.b])

    def heads(weight):
        return (z @ refs[weight]).reshape(2, 3, 2, 4).transpose(1, 2)

    def rotate(t):
        # Two complex coordinates per head, with angular speeds 1 and 1/100.
        angles = torch.arange(3)[:, None] * torch.tensor([1., 0.01], dtype=t.dtype)
        pairs = torch.view_as_complex(t.reshape(2, 2, 3, 2, 2))
        return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)

    q, k, v = map(heads, (attn.Wq, attn.Wk, attn.Wv))
    probs = (rotate(q) @ rotate(k).transpose(-2, -1) / 2).softmax(-1)
    residual = txs[0] + (probs @ v).transpose(1, 2).reshape(2, 3, 8) @ refs[attn.Wo]
    h = F.layer_norm(residual, (8,), refs[block.norm2.W], refs[block.norm2.b])
    gated = F.silu(F.linear(h, refs[ff.dense1.W])) * F.linear(h, refs[ff.dense3.W])
    target = residual + F.linear(gated, refs[ff.dense2.W])
    _check_hvp(out, target, xs, txs)


@pytest.mark.parametrize("fused,reference,values", [
    pytest.param(swish, F.silu, [[-100., -3., 2.5, 100.]], id="swish"),
    pytest.param(_swiglu, lambda a, b: F.silu(a) * b, [[-6., -3., 2.], [100., 100., 20.]], id="swiglu"),
])
def test_half_gate_keeps_large_products(lunar, gpu, fused, reference, values):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # The derivative along the gate multiplies the seed 1000 by values up to 100. This
    # exceeds 65504, the float16 limit, before the small slope makes it finite again.
    xs = [Tensor(v, dtype="float16", requires_grad=True) for v in values]
    refs = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
    y, target = fused(*xs), reference(*refs)
    assert callable(y._tensor_rules)  # the fused node, not its composite
    first = autograd.grad(y, xs, gpu.full(y.shape, 1000, dtype="float16"), create_graph=True)
    expected = torch.autograd.grad(target, refs, torch.full_like(target, 1000), create_graph=True)
    second = autograd.grad(first[0].sum(), xs)
    curve = torch.autograd.grad(expected[0].sum(), refs)
    for actual, ref in zip((*first, *second), (*expected, *curve), strict=True):
        # Results are rounded to float16, whose epsilon is about 1e-3.
        assert_close_torch(actual, ref.detach(), rtol=4e-3, atol=1e-3)
