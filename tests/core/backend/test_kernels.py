"""Custom CUDA kernels against the original CuPy path and CPU PyTorch."""

from functools import partial

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core.backend import backend, kernels
from lunarlearn.nn.activations.activations import gelu, swish
from lunarlearn.nn.layers import BatchNorm1D, BatchNorm2D, BatchNorm3D, Dense, GroupNorm, InstanceNorm, LayerNorm
from lunarlearn.nn.layers._normalization import _affine_normalize
from lunarlearn.nn.optim.optimizers import Adam, AdamW
from lunarlearn.nn.optim.schedulers import CosineAnnealing
from lunarlearn.nn.transformer.attention import FlashAttentionLike, ScaledDotProductAttention
from lunarlearn.nn.transformer.feedforward import FeedForward, _swiglu
from lunarlearn.nn.transformer.utils.positional_encoding import _rotate_pairs
from tests.helpers import assert_close_torch, check_grad, to_torch

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("kind", ["causal", "keys", None])
@pytest.mark.parametrize("precision", ["float64", "float32", "float16", "amp"])
def test_attention_scores(lunar, gpu, kind, precision):
    lunar.use_gpu(warmup=False)
    mixed = precision == "amp"
    lunar.set_dtype("float64" if precision == "float64" else "float32")
    lunar.set_mixed_precision(mixed)
    dtype = "float32" if mixed else precision
    half = mixed or dtype == "float16"
    rng = np.random.default_rng(42)
    arrays = [rng.normal(size=(2, 2, n, 4)).astype("float16" if half else dtype) for n in (4, 5, 5)]
    # Generate logits of +/-1000 in one row without amplifying roundoff
    # in dQ of unrelated queries that share the same keys.
    arrays[0][0, 0, 0] = [2000, 0, 0, 0]
    arrays[1][0, 0, :, 0] = [-1, 1, 0, 0, 0]
    keep = None
    if kind == "causal":
        keep = np.tri(4, 5, dtype=bool)
    elif kind == "keys":
        keep = np.array([[1, 0, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=bool)[:, None, None, :]
    allowed = None if keep is None else torch.from_numpy(keep)
    q, k, v = [to_torch(a.astype("float64"), requires_grad=True) for a in arrays]
    target = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    eye = torch.eye(5, dtype=q.dtype).expand(2, 2, 5, 5)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, eye, attn_mask=allowed)
    seed = rng.normal(size=expected.shape).astype("float16" if half else dtype)
    expected.backward(to_torch(seed.astype("float64")))
    for enabled in (False, True):
        xs = [lunar.Tensor(a, dtype=dtype, requires_grad=True) for a in arrays]
        mask = None if keep is None else lunar.Tensor(keep)
        with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
            output, weights = ScaledDotProductAttention()(*xs, mask=mask)
        if mask is not None:
            mask.data.fill(1)
        with lunar.custom_kernels(not enabled):
            weights.backward(gpu.asarray(seed, dtype=weights.dtype))
        actual = [output.data, weights.data, xs[0].grad, xs[1].grad]
        if kind == "keys":
            assert all(not a[1].any() for a in actual)
        if not enabled:
            plain = actual
            continue
        for result, old, ref in zip(actual, plain, [target, expected, q.grad, k.grad], strict=True):
            assert result.dtype == old.dtype
            tol = dict(rtol=0.01, atol=0.005) if half else {}
            assert_close_torch(result, ref, **tol)
            assert_close_torch(result, old, **tol)


def test_attention_dispatch(lunar, gpu, monkeypatch):
    class Custom(ScaledDotProductAttention):
        def _attend(self, *args):
            return super()._attend(*args)

    lunar.use_gpu(warmup=False)
    factory = kernels._attention_kernel
    calls = []

    def observe(*args):
        assert allowed
        calls.append(args)
        return factory(*args)

    monkeypatch.setattr(kernels, "_attention_kernel", observe)
    allowed = False
    x = lunar.Tensor(np.random.default_rng(7).normal(size=(1, 2, 3, 4)), requires_grad=True)
    layer = ScaledDotProductAttention()
    with lunar.custom_kernels(False):
        out, _ = layer(x, x, x)
        out.sum().backward()
    x.grad = None
    empty = x[:, :, :0]
    layer(x, empty, empty)
    for other in (FlashAttentionLike(), Custom()):
        other(x, x, x)
    for mode in ("relative", "alibi"):
        ScaledDotProductAttention()(x, x, x, pos_mode=mode)
    allowed = True
    mask = gpu.tri(3, dtype=bool)
    out, _ = layer(x, x, x, mask=mask)
    assert len(calls) == 1
    mask.fill(True)
    with lunar.custom_kernels(False):
        out.sum().backward(retain_graph=True)
        assert len(calls) == 2
        g, = lunar.autograd.grad(out.sum(), x, create_graph=True)
        h, = lunar.autograd.grad(g.sum(), x)
    tx = to_torch(x, requires_grad=True)
    scores = (tx @ tx.transpose(-1, -2)) / 2
    ref = scores.masked_fill(torch.ones(3, 3, dtype=torch.bool).triu(1), -torch.inf).softmax(-1) @ tx
    first, = torch.autograd.grad(ref.sum(), tx, create_graph=True)
    second, = torch.autograd.grad(first.sum(), tx)
    assert_close_torch(x.grad, first)
    assert_close_torch(g, first)
    assert_close_torch(h, second)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16"])
def test_attention_extreme_logits(lunar, gpu, dtype):
    lunar.use_gpu(warmup=False)
    scores = np.array([[-2000, 2000, 2000], [-2000, -2000, -2000]], dtype=dtype)
    seed = np.array([[1, 2, -2], [3, -3, 0]], dtype=dtype)
    tx = to_torch(scores.astype("float64"), requires_grad=True)
    expected = (tx / 2).softmax(-1)
    expected.backward(to_torch(seed.astype("float64")))
    for enabled in (False, True):
        x = lunar.Tensor(scores, dtype=dtype, requires_grad=True)
        with lunar.custom_kernels(enabled):
            p = ScaledDotProductAttention()._scores(x, 0.5, None, None)
        p.backward(gpu.asarray(seed))
        assert_close_torch(p, expected.detach().numpy().astype(dtype))
        assert_close_torch(x.grad, tx.grad.numpy().astype(dtype))


def _torch_rotary(x):
    length, dim = x.shape[-2:]
    angles = torch.outer(torch.arange(7, 7 + length, dtype=x.dtype),
                         10000 ** (-torch.arange(0, dim, 2, dtype=x.dtype) / dim))
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)


_FUSIONS = [
    ("rotary", partial(_rotate_pairs, start_pos=7), _torch_rotary, 1),
    ("gelu", gelu, partial(torch.nn.functional.gelu, approximate="tanh"), 1),
    ("gelu", partial(gelu, approximate=False), torch.nn.functional.gelu, 1),
    ("swish", swish, torch.nn.functional.silu, 1),
    ("swiglu", _swiglu, lambda a, b: torch.nn.functional.silu(a) * b, 2),
]


@pytest.mark.parametrize("name,fn,reference,count", _FUSIONS)
@pytest.mark.parametrize("precision", ["float64", "float32", "float16", "amp"])
def test_fusion_values_and_gradients(lunar, gpu, name, fn, reference, count, precision):
    lunar.use_gpu(warmup=False)
    mixed = precision == "amp"
    lunar.set_dtype("float64" if precision == "float64" else "float32")
    lunar.set_mixed_precision(mixed)
    dtype = "float32" if mixed else precision
    half = mixed or dtype == "float16"
    rng = np.random.default_rng(42)
    shapes = [(2, 1, 2), (2, 3, 5, 32)] if name == "rotary" else [(0, 4), (1,), (3, 5, 7)]
    for shape in shapes:
        # Use the same representable operands and seed for both paths and float64 torch.
        values = rng.normal(size=(count + 1, *shape)).astype("float16" if half else dtype)
        if name != "rotary" and values[0].size >= 10:
            values[0].flat[:10] = [0, -1e-6, 1e-6, -40, 40, -300, 300, -1e4, 1e4, np.nan]
        inputs = [to_torch(v.astype("float64"), requires_grad=True) for v in values[:-1]]
        expected = reference(*inputs)
        expected.backward(to_torch(values[-1].astype("float64")))
        targets = [expected, *(t.grad for t in inputs)]
        for enabled in (False, True):
            xs = [lunar.Tensor(v, dtype=dtype, requires_grad=True) for v in values[:-1]]
            with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
                out = fn(*xs)
            with lunar.custom_kernels(not enabled):
                out.backward(gpu.asarray(values[-1], dtype=out.dtype))
            actual = [out.data, *(x.grad for x in xs)]
            assert all(x.grad.dtype == x.dtype for x in xs)
            if not enabled:
                plain = actual
                continue
            assert out.grad_fn == name
            for result, original, ref in zip(actual, plain, targets, strict=True):
                assert result.dtype == original.dtype
                target = ref.detach().numpy()
                got, old = gpu.asnumpy(result), gpu.asnumpy(original)
                np.testing.assert_array_equal(np.isnan(got), np.isnan(target))
                finite = np.isfinite(target)
                if not half:
                    np.testing.assert_array_equal(np.isnan(got), np.isnan(old))
                    assert_close_torch(got[finite], target[finite])
                    assert_close_torch(got[finite], old[finite])
                    continue
                # An overflow in the unfused half cube must not hide a regression
                # elsewhere. Check recovered values separately from the L2 error.
                assert np.isfinite(got[finite]).all()
                recovered = finite & ~np.isfinite(old)
                np.testing.assert_array_equal(got[recovered], target[recovered].astype(got.dtype))
                common = finite & np.isfinite(old)
                error = np.linalg.norm(got[common] - target[common])
                previous = np.linalg.norm(old[common] - target[common])
                assert error <= previous


@pytest.mark.parametrize("name,fn,reference,count", _FUSIONS)
def test_fusion_dispatch(lunar, gpu, monkeypatch, name, fn, reference, count):
    lunar.use_gpu(warmup=False)
    values = np.random.default_rng(1).normal(size=(count, 2, 4))
    check_grad(fn, values)
    factory = getattr(kernels, f"_{name}_kernel")
    calls = []

    def observe(*args):
        assert allowed
        calls.append(args)
        return factory(*args)

    monkeypatch.setattr(kernels, f"_{name}_kernel", observe)
    allowed = False
    for device, dtype in (("cpu", "float64"), ("gpu", "int32"), ("gpu", "float64")):
        xs = [lunar.Tensor(v, device=device, dtype=dtype, requires_grad=dtype == "float64") for v in values]
        with lunar.custom_kernels(device == "cpu" or dtype == "int32"):
            out = fn(*xs)
        assert out.device == device
        if out.requires_grad:
            out.sum().backward()
    allowed = True
    seen = []
    xs[0].register_activation_hook(seen.append)
    out = fn(*xs)
    assert len(seen) == 1 and seen[0] is out and len(calls) == 1
    with lunar.custom_kernels(False):
        out.sum().backward()
    assert len(calls) == 2
    with backend.no_grad():
        result = fn(*xs)
    assert not result.requires_grad and not result._prev


@pytest.mark.parametrize("name,fn,reference,count", _FUSIONS)
@pytest.mark.parametrize("precision", ["float64", "float32", "amp"])
def test_fusion_second_order(lunar, gpu, name, fn, reference, count, precision):
    lunar.use_gpu(warmup=False)
    mixed = precision == "amp"
    lunar.set_dtype("float32" if mixed else precision)
    lunar.set_mixed_precision(mixed)
    values = np.random.default_rng(7).normal(size=(count, 2, 4)).astype("float32" if mixed else precision)
    refs = [to_torch(v, requires_grad=True) for v in values]
    target = reference(*refs)
    first = torch.autograd.grad(target.square().sum(), refs, create_graph=True)
    second = torch.autograd.grad(sum(g.sum() for g in first), refs)
    for enabled in (False, True):
        xs = [lunar.Tensor(v, requires_grad=True) for v in values]
        seen, grads = [], []
        if enabled:
            xs[0].register_activation_hook(seen.append)
            xs[0].register_grad_hook(grads.append)
        with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
            y = fn(*xs)
        g = lunar.autograd.grad((y * y).sum(), xs, create_graph=True)
        if enabled:
            assert len(seen) == len(grads) == 1
        h = lunar.autograd.grad(sum(t.sum() for t in g), xs)
        for result, ref in zip(g + h, first + second, strict=True):
            if mixed:
                assert_close_torch(result, ref, rtol=5e-3, atol=5e-3)
            else:
                assert_close_torch(result, ref)


def test_gelu_amp_graph_releases_input_cast(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    x = lunar.Tensor(gpu.ones((64, 128, 512), dtype="float32"), requires_grad=True)
    pool = gpu.cuda.MemoryPool()
    with gpu.cuda.using_allocator(pool.malloc), amp.autocast():
        y = gelu(x)
        assert y.requires_grad and y.dtype == np.float16
        assert pool.used_bytes() < 1.5 * y.data.nbytes


@pytest.mark.parametrize("name,fn,reference,count", _FUSIONS[1:])
def test_amp_replay_matches_backward(lunar, gpu, name, fn, reference, count):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.random.default_rng(42).normal(size=(count, 8, 32))
    xs = [lunar.Tensor(v, requires_grad=True) for v in values]
    with lunar.custom_kernels(True), amp.autocast():
        y = fn(*xs)
    loss = y.sum()
    ordinary = lunar.autograd.grad(loss, xs, retain_graph=True)
    replay = lunar.autograd.grad(loss, xs, create_graph=True)
    for g, expected in zip(replay, ordinary, strict=True):
        assert g.dtype == expected.dtype == np.float32
        assert_close_torch(g, expected)


@pytest.mark.parametrize("name,fn,reference,count", _FUSIONS[-2:])
@pytest.mark.parametrize("mixed", [False, True])
def test_half_swish_second_derivative_error(lunar, gpu, name, fn, reference, count, mixed):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(mixed)
    dtype = "float32" if mixed else "float16"
    values = np.random.default_rng(7).normal(size=(count, 32, 32)).astype(dtype)
    refs = [to_torch(v.astype("float64"), requires_grad=True) for v in values]
    first = torch.autograd.grad(reference(*refs).square().sum(), refs, create_graph=True)
    target = torch.autograd.grad(sum(g.sum() for g in first), refs)
    errors = []
    for enabled in (False, True):
        xs = [lunar.Tensor(v, dtype=dtype, requires_grad=True) for v in values]
        with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
            y = fn(*xs)
        g = lunar.autograd.grad((y * y).sum(), xs, create_graph=True)
        h = lunar.autograd.grad(sum(t.sum() for t in g), xs)
        errors.append([np.linalg.norm(gpu.asnumpy(t.data) - ref.numpy())
                       for t, ref in zip(h, target, strict=True)])
    assert np.all(np.array(errors[1]) <= errors[0])


@pytest.mark.parametrize("kind", ["default", "custom", "subclass", "regularizer"])
def test_swiglu_layer_selection(lunar, gpu, monkeypatch, kind):
    from lunarlearn.nn.layers import Activation
    from lunarlearn.nn.regularizers import Activity

    class Custom(Activation):
        pass

    lunar.use_gpu(warmup=False)
    layer = FeedForward(7, 3, activation="swiglu", keep_prob=1)
    if kind == "custom":
        layer.activation = Activation("tanh")
    elif kind == "subclass":
        layer.activation = Custom("swish")
    elif kind == "regularizer":
        layer.activation.activity_regularizer = Activity(0.5, mode="l2")

    calls = []
    factory = kernels._swiglu_kernel

    def observe(*args):
        calls.append(args)
        return factory(*args)

    monkeypatch.setattr(kernels, "_swiglu_kernel", observe)
    x = lunar.Tensor(np.random.default_rng(42).normal(size=(2, 4)), requires_grad=True)
    out = layer(x)
    out.sum().backward()
    assert len(calls) == (2 if kind == "default" else 0)
    if kind == "regularizer":
        assert len(layer.pop_activity_penalties()) == 1
    tx = to_torch(x, requires_grad=True)
    first, last, gate = [to_torch(d.W.data, requires_grad=True)
                         for d in (layer.dense1, layer.dense2, layer.dense3)]
    activate = torch.tanh if kind == "custom" else torch.nn.functional.silu
    expected = (activate(tx @ first.T) * (tx @ gate.T)) @ last.T
    expected.sum().backward()
    assert_close_torch(out, expected)
    for ours, ref in zip((x, layer.dense1.W, layer.dense2.W, layer.dense3.W), (tx, first, last, gate),
                         strict=True):
        assert_close_torch(ours.grad, ref.grad)


def test_swiglu_shared_input(lunar, gpu):
    lunar.use_gpu(warmup=False)
    x = lunar.Tensor([-2.0, 0.3, 5.0], requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    seen = []
    x.register_activation_hook(seen.append)
    result = _swiglu(x, x)
    first, = lunar.autograd.grad(result.sum(), x, create_graph=True)
    second, = lunar.autograd.grad(first.sum(), x)
    assert len(seen) == 1 and seen[0] is result
    target = torch.nn.functional.silu(tx) * tx
    g, = torch.autograd.grad(target.sum(), tx, create_graph=True)
    h, = torch.autograd.grad(g.sum(), tx)
    assert_close_torch(first, g)
    assert_close_torch(second, h)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_rotary_extremes_and_empty_sequence(lunar, gpu, dtype):
    lunar.use_gpu(warmup=False)
    values = np.array([[0, -1e-6, 1e-6, -40, 40, -300, 300, -1e4, 1e4, 0, np.nan, 1]], dtype=dtype)
    for enabled in (False, True):
        with lunar.custom_kernels(enabled):
            empty = lunar.Tensor(np.empty((0, 4)), dtype=dtype, requires_grad=True)
            _rotate_pairs(empty, 7).sum().backward()
            assert empty.grad.shape == (0, 4)
            # At the origin the rotation and its adjoint are identities.
            # Both components of a pair containing NaN are contaminated.
            x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
            y = _rotate_pairs(x, 0)
            y.backward(gpu.asarray(values))
            for result in (y.data, x.grad):
                np.testing.assert_array_equal(gpu.asnumpy(result[..., :-2]), values[..., :-2])
                assert gpu.isnan(result[..., -2:]).all()


def test_rotary_cached_positions(lunar, gpu):
    lunar.use_gpu(warmup=False)
    x = lunar.Tensor(np.random.default_rng(42).normal(size=(2, 3, 7, 32)))
    full = _rotate_pairs(x, 0)
    for i in range(7):
        token = _rotate_pairs(x[..., i:i + 1, :], i)
        gpu.testing.assert_array_equal(token.data, full.data[..., i:i + 1, :])


@pytest.mark.parametrize("approximate", [True, False])
def test_gelu_half_second_order_extremes(lunar, gpu, approximate):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    x = lunar.Tensor([-1e4, -300, -40, 40, 300, 1e4], dtype="float16", requires_grad=True)
    with amp.autocast():
        y = gelu(x, approximate=approximate)
    g, = lunar.autograd.grad(y.sum(), x, create_graph=True)
    h, = lunar.autograd.grad(g.sum(), x)
    assert_close_torch(g, np.array([0, 0, 0, 1, 1, 1]))
    assert_close_torch(h, np.zeros(6))


@pytest.mark.parametrize("optimizer", [Adam, AdamW])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (7,), (3, 5, 2), (0, 3)])
def test_adam_five_steps(lunar, gpu, optimizer, dtype, shape):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    rng = np.random.default_rng(42)
    values = rng.standard_normal(shape).astype(dtype)
    p, plain = lunar.Parameter(values), lunar.Parameter(values)
    if len(shape) == 3:
        p.data = gpu.asfortranarray(p.data)
        assert p.data.flags.f_contiguous
    p.lr_scale = plain.lr_scale = 0.75
    if shape == (1,):
        p.base_lr = plain.base_lr = 0.045
    options = dict(learning_rate=0.1, beta1=0.8, beta2=0.95, epsilon=0.02)
    opt, baseline = optimizer(**options), optimizer(**options)
    ref = to_torch(values, requires_grad=True)
    reference = getattr(torch.optim, optimizer.__name__)([ref], lr=0.1, betas=(0.8, 0.95), eps=0.02)
    scheduler = CosineAnnealing(baseline, "learning_rate", max_epochs=7)
    weights = p.data
    buffers = {}
    for i in range(5):
        scheduler.step(i)
        opt.learning_rate = baseline.learning_rate
        rate = p.base_lr if p.base_lr is not None else float(opt.learning_rate)
        reference.param_groups[0]["lr"] = rate * p.lr_scale
        g = rng.standard_normal(shape).astype(dtype)
        p.grad = plain.grad = gpu.asarray(g)
        ref.grad = to_torch(g)
        opt.step([p])
        with lunar.custom_kernels(False):
            baseline.step([plain])
        reference.step()
        assert p.data is weights
        assert opt.t == opt.state[p]["step"] == i + 1
        assert_close_torch(p.data, plain.data)
        assert_close_torch(p.data, ref)
        for key, name in (("m", "exp_avg"), ("v", "exp_avg_sq")):
            buf = opt.state[p][key]
            assert_close_torch(buf, baseline.state[plain][key])
            assert_close_torch(buf, reference.state[ref][name])
            if i:
                assert buf is buffers[key]
        if i == 1:
            resumed = optimizer(**options)
            resumed.load_state_dict(opt.state_dict(p), p)
            opt = resumed
        buffers = opt.state[p].copy()


@pytest.mark.parametrize("optimizer", [Adam, AdamW])
def test_adam_switch_and_fallback(lunar, gpu, optimizer, monkeypatch):
    lunar.use_gpu(warmup=False)
    p = lunar.Parameter([1.0, -0.5])
    opt = optimizer(0.05)
    factory = kernels._adam_kernel
    calls = []

    def counted():
        calls.append(True)
        return factory()

    def forbidden():
        pytest.fail("The reference path requested a CUDA kernel")

    monkeypatch.setattr(kernels, "_adam_kernel", forbidden)
    p.grad = gpu.ones_like(p.data)
    with lunar.custom_kernels(False):
        opt.step([p])
    p.grad = p.grad.astype("float32")
    opt.step([p])
    p.grad = gpu.ones_like(p.data)
    opt.enable_weight_decay = True
    p.weight_decay = gpu.asarray(0.2)
    opt.step([p])
    p.weight_decay = 0.2
    monkeypatch.setattr(kernels, "_adam_kernel", counted)
    opt.step([p])
    assert calls == [True]


@pytest.mark.parametrize("optimizer", [Adam, AdamW])
def test_adam_zero_decay_and_device_rate_without_sync(lunar, gpu, optimizer):
    import cupyx

    lunar.use_gpu(warmup=False)
    p = lunar.Parameter([np.inf, 1.0])
    p.weight_decay = 0.0
    p.grad = gpu.ones_like(p.data)
    opt = optimizer()
    opt.learning_rate = gpu.asarray(0.125, dtype="float32")
    with cupyx.allow_synchronize(False):
        opt.step([p])
    assert_close_torch(p.data, np.array([np.inf, 1 - 0.125 / (1 + opt.epsilon)]))


@pytest.mark.parametrize("rate", [0.25, np.array(0.25)])
def test_adamw_decays_old_weights_with_host_rate(lunar, gpu, rate):
    lunar.use_gpu(warmup=False)
    p = lunar.Parameter([2.0])
    p.grad = gpu.ones_like(p.data)
    opt = AdamW(epsilon=0.5, weight_decay=0.1)
    kernels.adam_step(p.data, p.grad, gpu.zeros_like(p.data), gpu.zeros_like(p.data),
                      rate, opt.beta1, opt.beta2, opt.epsilon, opt.weight_decay, 1)
    assert_close_torch(p.data, np.array([2.0 * (1 - 0.25 * 0.1) - 0.25 / 1.5]))


@pytest.mark.parametrize("optimizer", [Adam, AdamW])
@pytest.mark.parametrize("param_settings, layer_settings, rate, decay", [
    ({}, {"lr_scale": 0.5}, 0.05, 0.2),
    ({}, {"base_lr": 0.03}, 0.03, 0.2),
    ({"base_lr": 0.04}, {}, 0.04, 0.2),
    ({"base_lr": 0.04}, {"base_lr": 0.03, "lr_scale": 0.5}, 0.02, 0.2),
    ({"lr_scale": 0.25}, {"lr_scale": 0.5}, 0.025, 0.2),
    ({}, {"weight_decay": 0.4}, 0.1, 0.4),
    ({"weight_decay": 0.6, "weight_decay_scale": 0.5}, {"weight_decay_scale": 0.5}, 0.1, 0.15),
    ({}, {"decay_exempt": True}, 0.1, 0.0),
])
def test_adam_layer_settings(lunar, gpu, monkeypatch, optimizer, param_settings, layer_settings, rate, decay):
    lunar.use_gpu(warmup=False)
    values = np.array([1.5, -2.0, 0.25])
    param, layer = lunar.Parameter(values), Dense(1)
    for owner, settings in ((param, param_settings), (layer, layer_settings)):
        for name, value in settings.items():
            setattr(owner, name, value)
    opt = optimizer(0.1)
    opt.enable_weight_decay, opt.weight_decay = True, 0.2
    # Adam with decoupled decay is AdamW, so one PyTorch class checks both.
    ref = to_torch(values, requires_grad=True)
    reference = torch.optim.AdamW([ref], lr=rate, weight_decay=decay)
    steps = []
    update = kernels.adam_step
    monkeypatch.setattr(kernels, "adam_step", lambda *args: (steps.append(True), update(*args)))
    for scale in (1.0, -0.5, 2.0):
        gradient = scale * np.array([0.3, -1.0, 2.0])
        param.grad, ref.grad = gpu.asarray(gradient), to_torch(gradient)
        opt.step([{"param": param, "layer": layer}])
        reference.step()
        assert_close_torch(param.data, ref)
    assert len(steps) == 3


@pytest.mark.parametrize("dtype, large", [("float32", 1e25), ("float64", 1e160)])
def test_adam_extreme_gradients_and_views(lunar, gpu, dtype, large):
    # large**2 overflows to inf and (1 / large)**2 underflows to 0. Only the entries that
    # are NaN or inf in the CuPy path and in PyTorch may be so after the kernel.
    lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    gradient = np.array([[0.0, 1.0, np.nan], [np.inf, -np.inf, large], [-large, 1 / large, -2.0]], dtype)
    values = np.arange(9, dtype=dtype).reshape(3, 3) - 4
    results = []
    for enabled in (True, False):
        param = lunar.Parameter(values)
        # A strided view: the gaps between its elements must stay untouched.
        memory = gpu.full((6, 6), 7, dtype=dtype)
        param.data = memory[::2, ::2]
        param.data[...] = gpu.asarray(values)
        opt = AdamW(0.1)
        with lunar.custom_kernels(enabled):
            for _ in range(3):
                param.grad = gpu.asfortranarray(gpu.asarray(gradient))
                opt.step([param])
        assert (memory[1::2] == 7).all() and (memory[:, 1::2] == 7).all()
        results.append([gpu.asnumpy(a) for a in (param.data, opt.state[param]["m"], opt.state[param]["v"])])
    ref = to_torch(values, requires_grad=True)
    reference = torch.optim.AdamW([ref], lr=0.1)
    for _ in range(3):
        ref.grad = to_torch(gradient)
        reference.step()
    rtol = 1e-4 if dtype == "float32" else 1e-6
    for actual, expected in zip(results[0], results[1], strict=True):
        np.testing.assert_allclose(actual, expected, rtol=rtol, equal_nan=True)
    np.testing.assert_allclose(results[0][0], ref.detach().numpy(), rtol=rtol, equal_nan=True)


def test_adam_host_rate_keeps_double_precision(lunar, gpu):
    # With a constant gradient of 1 the first step is exactly lr when eps = 0.
    w = gpu.zeros(1)
    kernels.adam_step(w, gpu.ones(1), gpu.zeros(1), gpu.zeros(1), 0.1, 0.9, 0.999, 0.0, 0.0, 1)
    np.testing.assert_allclose(gpu.asnumpy(w), [-0.1], rtol=1e-12)


def test_adam_kernel_is_built_once(gpu):
    assert kernels._adam_kernel() is kernels._adam_kernel()


def test_adam_array_decay_scale_uses_reference_path(lunar, gpu, monkeypatch):
    # The scale turns a plain decay into a float32 array, which the kernel cannot
    # take next to float64 weights.
    lunar.use_gpu(warmup=False)
    monkeypatch.setattr(kernels, "adam_step", lambda *args: pytest.fail("Array decay reached the kernel"))
    param = lunar.Parameter([2.0])
    param.weight_decay_scale = gpu.asarray(0.5, dtype="float32")
    param.grad = gpu.zeros_like(param.data)
    AdamW(0.1, weight_decay=0.4).step([param])
    assert_close_torch(param.data, np.array([2.0 * (1 - 0.1 * 0.4 * 0.5)]))


def test_adam_layer_array_rate_scale(lunar, gpu):
    # A float32 scale stored on the layer cannot be a kernel argument next to float64
    # weights, so it has to multiply the rate before the kernel, like a parameter scale.
    lunar.use_gpu(warmup=False)
    param, layer = lunar.Parameter([2.0]), Dense(1)
    layer.lr_scale = gpu.asarray(0.5, dtype="float32")
    param.grad = gpu.ones_like(param.data)
    AdamW(0.1, epsilon=0.25, weight_decay=0.2).step([{"param": param, "layer": layer}])
    assert_close_torch(param.data, np.array([2 * (1 - 0.05 * 0.2) - 0.05 / 1.25]))


@pytest.mark.parametrize("name", ["beta1", "beta2", "epsilon"])
def test_adam_array_hyperparameter(lunar, gpu, monkeypatch, name):
    lunar.use_gpu(warmup=False)
    monkeypatch.setattr(kernels, "adam_step", lambda *args: pytest.fail("Expected the reference path"))
    results = []
    for enabled in (False, True):
        param = lunar.Parameter([2.0, -0.5])
        param.grad = gpu.ones_like(param.data)
        opt = Adam(0.1)
        setattr(opt, name, gpu.asarray(0.25, dtype="float32"))
        with lunar.custom_kernels(enabled):
            opt.step([param])
        results.append((param.data, opt.state[param]["m"], opt.state[param]["v"]))
    for actual, expected in zip(*results, strict=True):
        assert_close_torch(actual, expected)


@pytest.mark.parametrize("scale", [1.0, 0.25])
@pytest.mark.parametrize("array_scale", [False, True])
def test_adam_device_rate_scale(lunar, gpu, monkeypatch, scale, array_scale):
    import cupyx

    lunar.use_gpu(warmup=False)
    param, layer = lunar.Parameter([2.0]), Dense(1)
    param.grad = gpu.ones_like(param.data)
    param.lr_scale = gpu.asarray(scale) if array_scale else scale
    layer.lr_scale = 0.5
    opt = AdamW(0.1, epsilon=0.25, weight_decay=0.2)
    get_lr = opt._get_lr
    calls = []

    def tracked(*args):
        calls.append(True)
        return get_lr(*args)

    monkeypatch.setattr(opt, "_get_lr", tracked)
    with cupyx.allow_synchronize(array_scale):
        opt.step([{"param": param, "layer": layer}])
    assert len(calls) == int(array_scale)
    rate = 0.1 * (0.5 if scale == 1.0 else scale)
    assert_close_torch(param.data, np.array([2 * (1 - rate * 0.2) - rate / 1.25]))


# The reference and kernel paths start with identical affine parameters.
@pytest.mark.parametrize("dtype", ["float32", "float64", "amp"])
@pytest.mark.parametrize("kind, shape", [
    ("last", (3, 4, 5)), ("tuple", (3, 2, 4, 5)), ("all", (2, 3, 4)),
    ("singleton", (3, 1)), ("empty", (0, 4)), ("group", (2, 4, 3, 5)),
    ("instance", (2, 4, 3, 5)), ("batch", (4, 3, 5)),
    ("batch", (4, 3, 2, 5)), ("batch", (4, 3, 2, 3, 5)),
])
def test_affine_normalization(lunar, gpu, dtype, kind, shape):
    lunar.use_gpu(warmup=False)
    mixed = dtype == "amp"
    dtype = "float32" if mixed else dtype
    lunar.set_dtype(dtype)
    eps = 0.013
    if kind == "batch":
        make = (BatchNorm1D, BatchNorm2D, BatchNorm3D)[len(shape) - 3]
        reference = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)[len(shape) - 3]
        ref = reference(shape[1], eps=eps)
    elif kind == "group":
        make = partial(GroupNorm, 2)
        ref = torch.nn.GroupNorm(2, shape[1], eps=eps)
    elif kind == "instance":
        make = partial(InstanceNorm, 2)
        ref = torch.nn.InstanceNorm2d(shape[1], eps=eps, affine=True)
    else:
        axis = {"tuple": (2, 3), "all": None}.get(kind, -1)
        make = partial(LayerNorm, axis=axis)
        ref = torch.nn.LayerNorm(shape[-1:] if axis == -1 else shape[-2:], eps=eps)

    ref = ref.to(dtype=getattr(torch, dtype))
    layers = [make(epsilon=eps) for _ in range(2)]
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for target in (ref.weight, ref.bias):
            target.copy_(to_torch(rng.normal(size=target.shape).astype(dtype)))
        for layer in layers:
            layer.initialize(shape if isinstance(layer, LayerNorm) else shape[1:])
            for param, target in ((layer.W, ref.weight), (layer.b, ref.bias)):
                param.data[...] = gpu.asarray(target.numpy()).reshape(param.shape)

    for step in range(4 if kind == "batch" else 1):
        if step == 3:
            ref.eval()
            for layer in layers:
                layer.eval()
        values = (rng.normal(size=shape) + step).astype("float16" if mixed else dtype)
        upstream = rng.normal(size=shape).astype(dtype)
        ref.zero_grad()
        tx = to_torch(values.astype(dtype), requires_grad=True)
        expected = ref(tx)
        expected.backward(to_torch(upstream))
        targets = [expected, tx.grad.half() if mixed else tx.grad, ref.weight.grad, ref.bias.grad]
        if kind == "batch":
            targets.extend([ref.running_mean, ref.running_var])

        plain = None
        for enabled, layer in enumerate(layers):
            layer.zero_grad()
            x = lunar.Tensor(values, dtype=values.dtype, requires_grad=True)
            seen = []
            x.register_activation_hook(seen.append)
            with lunar.custom_kernels(bool(enabled)), amp.autocast(enabled=mixed):
                y = layer(x)
            assert len(seen) == 1
            assert y.dtype == dtype and x.dtype == values.dtype
            with lunar.custom_kernels(not enabled):
                y.backward(gpu.asarray(upstream))
            actual = [y.data, x.grad, layer.W.grad, layer.b.grad]
            if kind == "batch":
                actual.extend([layer.running_mean, layer.running_var])
            for i, (array, target) in enumerate(zip(actual, targets, strict=True)):
                assert array.dtype == target.detach().numpy().dtype
                assert_close_torch(array.reshape(target.shape), target)
                if plain is not None:
                    assert_close_torch(array, plain[i])
            if not enabled:
                plain = actual


@pytest.mark.parametrize("special", ["constant", "large", "nan"])
def test_layernorm_centered_variance(lunar, gpu, special):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    values = np.array([[1, 2, 3, 4], [-2, 2, -1, 1]], dtype="float32")
    if special == "constant":
        values[0] = 3
    elif special == "large":
        values += 10000
    else:
        values[0, 2] = np.nan
    grad = np.array([[1, -2, 0, 1], [4, -1, 3, 2]], dtype="float32")
    tx = to_torch(values, requires_grad=True)
    centered = tx - tx.mean(-1, keepdim=True)
    expected = centered / torch.sqrt(centered.square().mean(-1, keepdim=True) + 1e-5)
    expected.backward(to_torch(grad))
    for enabled in (False, True):
        x = lunar.Tensor(values, requires_grad=True)
        with lunar.custom_kernels(enabled):
            y = LayerNorm()(x)
            y.backward(gpu.asarray(grad))
        for array, target in ((y.data, expected), (x.grad, tx.grad)):
            np.testing.assert_allclose(gpu.asnumpy(array), target.detach().numpy(),
                                       rtol=1e-4, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("kind", ["last", "positive", "tuple", "all", "train", "eval", "singleton", "empty"])
def test_normalization_switch(lunar, gpu, monkeypatch, kind):
    lunar.use_gpu(warmup=False)
    names = ["_variance_kernel", "_normalize_kernel", "_projection_kernel", "_normalize_grad_kernel"]
    calls = []

    def spy(name, factory):
        def counted():
            if not enabled:
                pytest.fail("The reference path requested a normalization kernel")
            calls.append(name)
            return factory()
        return counted

    for name in names:
        monkeypatch.setattr(kernels, name, spy(name, getattr(kernels, name)))
    for enabled in (False, True):
        shape = {"singleton": (17, 1), "empty": (0, 3, 4)}.get(kind, (2, 3, 4))
        x = lunar.Tensor(gpu.ones(shape), requires_grad=True)
        if kind in ("train", "eval"):
            layer = BatchNorm1D()
            if kind == "eval":
                layer.eval()
        else:
            layer = LayerNorm(axis={"tuple": (1, 2), "all": None, "positive": 2}.get(kind, -1))
        with lunar.custom_kernels(enabled):
            y = layer(x)
        with lunar.custom_kernels(not enabled):
            y.backward(gpu.ones_like(y.data))
        assert calls == (names if enabled and kind in ("last", "positive") else [])


@pytest.mark.parametrize("shape", [(17, 1), (33, 7, 1)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_singleton_input_gradient(lunar, gpu, shape, dtype):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    rng = np.random.default_rng(42)
    layer = LayerNorm()
    layer.initialize(shape)
    layer.W.data[...] = rng.normal()
    x = lunar.Tensor(rng.normal(size=shape).astype(dtype), requires_grad=True)
    with lunar.custom_kernels(True):
        y = layer(x)
    y.backward(gpu.asarray(rng.normal(size=shape), dtype=dtype))
    # Each value equals its own mean, so the output is independent of x.
    np.testing.assert_array_equal(gpu.asnumpy(x.grad), np.zeros(shape, dtype=dtype))


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("kernel", [2, 3, 5, 7, (3, 1), (2, 5)])
def test_window_grid(lunar, gpu, dtype, kernel):
    from lunarlearn.core.tensor import utils

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float64" if dtype == "float64" else "float32")
    rng = np.random.default_rng(42)
    for stride in (1, 2, 3, (1, 2)):
        for dilation in (1, 2):
            shape = (1, 1, 16, 17) if stride == 3 else (3, 2, 16, 17)
            values = rng.standard_normal(shape).astype(dtype)
            x = gpu.asarray(values)
            args = kernel, stride, dilation
            options = dict(kernel_size=kernel, stride=stride, dilation=dilation)
            unfolded = torch.nn.functional.unfold(torch.from_numpy(values).double(), **options)
            expected = unfolded.permute(1, 2, 0).reshape(unfolded.size(1), -1)
            # Dyadic weights make the fold independent of torch's summation order.
            weights = rng.integers(-1000, 1000, size=expected.shape).astype(dtype) / 128
            cols = gpu.asarray(weights)
            blocks = torch.from_numpy(weights).double().reshape(expected.size(0), -1, shape[0])
            folded = torch.nn.functional.fold(blocks.permute(2, 0, 1), shape[2:], **options)
            with lunar.custom_kernels(False):
                plain = utils.im2col(x, *args)
                total = utils.col2im(cols, shape, *args)
            actual = utils.im2col(x, *args)
            image = utils.col2im(cols, shape, *args)
            assert actual.shape == expected.shape and image.shape == shape
            assert actual.dtype == image.dtype == np.dtype(dtype)
            assert actual.get().tobytes() == plain.get().tobytes() == expected.numpy().astype(dtype).tobytes()
            assert image.get().tobytes() == total.get().tobytes() == folded.numpy().astype(dtype).tobytes()
            assert image.flags.c_contiguous and actual.flags.c_contiguous


@pytest.mark.parametrize("master", ["float32", "float64"])
def test_window_accumulation_order(lunar, gpu, master):
    from lunarlearn.core.tensor import utils

    lunar.use_gpu(warmup=False)
    lunar.set_dtype(master)
    rng = np.random.default_rng(23)
    for dtype in ("float16", master):
        cols = gpu.asarray(rng.standard_normal((49, 64)).astype(dtype))
        with lunar.custom_kernels(False):
            expected = utils.col2im(cols, (1, 1, 14, 14), 7, 1)
        actual = utils.col2im(cols, (1, 1, 14, 14), 7, 1)
        assert actual.get().tobytes() == expected.get().tobytes()


@pytest.mark.parametrize("mixed", [False, True])
def test_window_switch_and_adjoint(lunar, gpu, monkeypatch, mixed):
    from lunarlearn.core.tensor import utils

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    calls = []

    factory = kernels._col2im_kernel

    def counted():
        assert enabled
        calls.append("fold")
        return factory()

    monkeypatch.setattr(kernels, "_col2im_kernel", counted)
    values = np.arange(2 * 3 * 7 * 9, dtype="float32").reshape(2, 3, 7, 9) / 128
    for enabled in (False, True):
        x = lunar.Tensor(values, requires_grad=True)
        with lunar.custom_kernels(enabled), amp.autocast(enabled=mixed):
            cols = lunar.ops.im2col(x, 3, 2)
            image = lunar.ops.col2im(cols, x.shape, 3, 2)
        with lunar.custom_kernels(not enabled):
            image.backward(gpu.ones_like(image.data))
        result = [a.get() for a in (cols.data, image.data, x.grad)]
        if not enabled:
            plain = result
        else:
            for a, b in zip(result, plain, strict=True):
                np.testing.assert_array_equal(a, b)
    assert calls == ["fold"] * 2
    ref = to_torch(values, requires_grad=True)
    windows = torch.nn.functional.unfold(ref, 3, stride=2)
    folded = torch.nn.functional.fold(windows, (7, 9), 3, stride=2)
    folded.sum().backward()
    np.testing.assert_array_equal(result[1], folded.detach().numpy())
    np.testing.assert_array_equal(result[2], ref.grad.numpy())

    calls.clear()
    utils.col2im(x.data.reshape(3, -1), x.shape, 1, 1)
    utils.col2im(cols.data.astype("int32"), x.shape, 3, 2)
    utils.col2im(gpu.asfortranarray(cols.data), x.shape, 3, 2)
    assert not calls

    ref = to_torch(values, requires_grad=True)
    expected = torch.nn.functional.avg_pool2d(ref, 3, 2)
    expected.sum().backward()
    x = lunar.Tensor(values, requires_grad=True)
    pooled = lunar.ops.avg_pool2d(x, 3, 2, 0)
    pooled.backward(gpu.ones_like(pooled.data))
    assert_close_torch(pooled, expected)
    assert_close_torch(x.grad, ref.grad)
    assert calls == ["fold"]


@pytest.mark.parametrize("factory", [
    "_variance_kernel", "_normalize_kernel", "_projection_kernel", "_normalize_grad_kernel", "_col2im_kernel",
])
def test_kernels_are_built_once(gpu, factory):
    build = getattr(kernels, factory)
    assert build() is build()


def test_normalization_mixed_dtypes_use_reference_path(lunar, gpu):
    # The kernels take one dtype. Float64 inputs with float32 parameters must fall back.
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    rng = np.random.default_rng(42)
    values, upstream = rng.normal(size=(2, 3, 5, 4))
    layer = LayerNorm()
    layer.initialize(values.shape)
    layer.W.data[...] = gpu.asarray([0.5, -2, 1.5, 3])
    x = lunar.Tensor(values, dtype="float64", requires_grad=True)
    y = layer(x)
    y.backward(gpu.asarray(upstream))
    ref = to_torch(values, requires_grad=True)
    weight = torch.tensor([0.5, -2, 1.5, 3], dtype=torch.float64)
    expected = torch.nn.functional.layer_norm(ref, (4,), weight, eps=1e-5)
    expected.backward(to_torch(upstream))
    assert y.dtype == x.grad.dtype == np.float64
    assert_close_torch(y, expected)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("kind", ["float32", "float64", "scalar"])
def test_layernorm_epsilon_dispatch(lunar, gpu, monkeypatch, kind):
    import cupyx

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    values, upstream = np.random.default_rng(42).normal(size=(2, 3, 5)).astype("float32")
    eps = 0.125
    ref = to_torch(values, requires_grad=True)
    weight, bias = torch.ones(5, requires_grad=True), torch.zeros(5, requires_grad=True)
    expected = torch.nn.functional.layer_norm(ref, (5,), weight, bias, eps)
    expected.backward(to_torch(upstream))
    names = ["_variance_kernel", "_normalize_kernel", "_projection_kernel", "_normalize_grad_kernel"]
    calls = []

    def observe(name, factory):
        assert enabled and kind == "scalar"
        calls.append(name)
        return factory()

    for name in names:
        monkeypatch.setattr(kernels, name, partial(observe, name, getattr(kernels, name)))
    for enabled in (False, True):
        layer = LayerNorm()
        layer.epsilon = np.float64(eps) if kind == "scalar" else gpu.asarray(eps, dtype=kind)
        x = lunar.Tensor(values, requires_grad=True)
        layer.initialize(x.shape)
        with lunar.custom_kernels(enabled), cupyx.allow_synchronize(False):
            y = layer(x)
        y.backward(gpu.asarray(upstream))
        actual = (y.data, x.grad, layer.W.grad, layer.b.grad)
        if not enabled:
            baseline = actual
        for result, original, target in zip(actual, baseline, (expected, ref.grad, weight.grad, bias.grad),
                                            strict=True):
            assert_close_torch(result, target)
            assert_close_torch(result, original)
    assert calls == (names if kind == "scalar" else [])


def test_normalization_returns_population_statistics(lunar, gpu):
    lunar.use_gpu(warmup=False)
    values = np.random.default_rng(42).normal(size=(3, 5)) + 2
    _, mean, var = _affine_normalize(lunar.Tensor(values), lunar.Tensor(np.ones(5)),
                                     lunar.Tensor(np.zeros(5)), 0.1, axis=-1)
    assert_close_torch(mean, to_torch(values.mean(-1, keepdims=True)))
    assert_close_torch(var, to_torch(values.var(-1, keepdims=True)))


@pytest.mark.parametrize("stride, dilation", [((2, 1), (1, 3)), ((1, 3), (3, 1)), ((3, 2), (2, 3))])
def test_fold_uses_each_axis_setting(lunar, gpu, stride, dilation):
    # Different settings per axis expose rows that use the column step, or the reverse.
    from lunarlearn.core.tensor import utils

    lunar.use_gpu(warmup=False)
    shape, kernel = (2, 3, 13, 15), (3, 2)
    options = dict(kernel_size=kernel, stride=stride, dilation=dilation)
    windows = [(size - d * (k - 1) - 1) // s + 1
               for size, k, s, d in zip(shape[2:], kernel, stride, dilation, strict=True)]
    cols = np.random.default_rng(42).normal(size=(18, windows[0] * windows[1] * 2))
    expected = torch.nn.functional.fold(
        torch.from_numpy(cols).reshape(18, -1, 2).permute(2, 0, 1), shape[2:], **options)
    assert_close_torch(utils.col2im(gpu.asarray(cols), shape, kernel, stride, dilation), expected)


def test_fold_rejects_a_wrong_column_count(lunar, gpu):
    # The kernel indexes raw memory, so an inconsistent shape must fail before it.
    from lunarlearn.core.tensor import utils

    lunar.use_gpu(warmup=False)
    with pytest.raises(ValueError):
        utils.col2im(gpu.ones((4, 10)), (1, 1, 4, 4), 2, 1)


@pytest.mark.parametrize("name,args", [("rotary", ()), ("gelu", (np.dtype("float32"), True, False)),
                                       ("swish", (np.dtype("float32"), False)),
                                       ("swiglu", (np.dtype("float32"), True))])
def test_fusions_are_built_once(gpu, name, args):
    # A new fused function on every call would trace the Python code again.
    build = getattr(kernels, f"_{name}_kernel")
    assert build(*args) is build(*args)


def test_rotary_half_uses_full_precision_angles(lunar, gpu):
    # e * cos - o * sin nearly cancels for some pairs. Tables rounded to half would
    # leave an error of up to 1024 * 2**-11, far above the rounding of the result.
    lunar.use_gpu(warmup=False)
    x = lunar.Tensor(np.full((64, 32), 1024), dtype="float16", requires_grad=True)
    y = _rotate_pairs(x, 7)
    y.backward(x.data)
    ref = to_torch(np.full((64, 32), 1024.0), requires_grad=True)
    expected = _torch_rotary(ref)
    expected.backward(ref.detach())
    assert y.grad_fn == "rotary" and y.dtype == x.grad.dtype == np.float16
    half = np.finfo("float16").eps
    assert_close_torch(y, expected, rtol=half, atol=1e-3)
    assert_close_torch(x.grad, ref.grad, rtol=half, atol=1e-3)


@pytest.mark.parametrize("kind", ["broadcast", "dtypes", "frozen gate", "frozen value"])
def test_swiglu_unequal_operands(lunar, gpu, kind):
    # The fusion needs equal shapes and dtypes. A frozen operand must not receive .grad.
    lunar.use_gpu(warmup=False)
    a, b = np.random.default_rng(42).normal(size=(2, 3, 4))
    if kind == "broadcast":
        b = b[:1]
    gate = lunar.Tensor(a, dtype="float32" if kind == "dtypes" else "float64", requires_grad=kind != "frozen gate")
    value = lunar.Tensor(b, dtype="float64", requires_grad=kind != "frozen value")
    y = _swiglu(gate, value)
    y.sum().backward()
    # Start from the stored gate, which is rounded for float32.
    refs = [to_torch(gpu.asnumpy(t.data).astype("float64"), requires_grad=t.requires_grad) for t in (gate, value)]
    expected = torch.nn.functional.silu(refs[0]) * refs[1]
    expected.sum().backward()
    assert y.dtype == np.float64
    # Half of the gate path runs in float32 for mixed dtypes.
    rtol, atol = (1e-4, 1e-5) if kind == "dtypes" else (1e-6, 1e-8)
    assert_close_torch(y, expected, rtol=rtol, atol=atol)
    for ours, ref in zip((gate, value), refs, strict=True):
        if ref.requires_grad:
            assert ours.grad.shape == ours.shape and ours.grad.dtype == ours.dtype
            assert_close_torch(ours.grad, ref.grad, rtol=rtol, atol=atol)
        else:
            assert ours.grad is None


def test_layernorm_array_epsilon_is_copied(lunar, gpu):
    # A differentiable backward rebuilds the statistics, so it needs the epsilon of the forward.
    lunar.use_gpu(warmup=False)
    values, upstream = np.random.default_rng(42).normal(size=(2, 3, 5))
    layer = LayerNorm()
    layer.epsilon = gpu.asarray(0.125)
    x = lunar.Tensor(values, requires_grad=True)
    y = layer(x)
    layer.epsilon[...] = 5
    g, = lunar.autograd.grad(y, x, gpu.asarray(upstream), create_graph=True)
    ref = to_torch(values, requires_grad=True)
    expected = torch.nn.functional.layer_norm(ref, (5,), eps=0.125)
    assert_close_torch(g, torch.autograd.grad(expected, ref, to_torch(upstream))[0])


@pytest.mark.parametrize("masked", [False, True])
def test_attention_fusions_are_built_once(gpu, masked):
    # A new set of fused functions on every call would trace the Python code again.
    args = np.dtype("float32"), masked
    assert kernels._attention_kernel(*args) is kernels._attention_kernel(*args)


def test_attention_half_scores_keep_full_precision(lunar, gpu):
    # Half sums over 512 keys and rounded weights in the projection would both
    # exceed one rounding of the exact result.
    lunar.use_gpu(warmup=False)
    rng = np.random.default_rng(42)
    scores, seed = rng.normal(size=(2, 1, 1, 8, 512)).astype("float16")
    seed += 8  # g - sum(g * p) cancels, so errors of p are amplified
    x = lunar.Tensor(scores, dtype="float16", requires_grad=True)
    p = ScaledDotProductAttention()._scores(x, 0.5, None, None)
    p.backward(gpu.asarray(seed))
    ref = to_torch(scores.astype("float64"), requires_grad=True)
    expected = (ref * 0.5).softmax(-1)
    expected.backward(to_torch(seed.astype("float64")))
    assert p.grad_fn == "attention_scores" and p.dtype == x.grad.dtype == np.float16
    half = np.finfo("float16").eps
    assert_close_torch(p, expected, rtol=half, atol=1e-7)
    assert_close_torch(x.grad, ref.grad, rtol=half, atol=1e-7)


@pytest.mark.parametrize("dtype", ["bool", "int32"])
def test_attention_mask_larger_than_batch(lunar, gpu, dtype):
    # Three masks share one set of scores, whose gradient sums over all of them.
    lunar.use_gpu(warmup=False)
    rng = np.random.default_rng(42)
    scores, seed = rng.normal(size=(1, 2, 4, 5)), rng.normal(size=(3, 2, 4, 5))
    keep = rng.random((3, 1, 4, 5)) < 0.6
    keep[..., 0] = True
    x = lunar.Tensor(scores, dtype="float64", requires_grad=True)
    p = ScaledDotProductAttention()._scores(x, 0.5, gpu.asarray(keep, dtype=dtype), None)
    p.backward(gpu.asarray(seed))
    ref = to_torch(scores, requires_grad=True)
    expected = (ref * 0.5).masked_fill(~torch.from_numpy(keep), -torch.inf).softmax(-1)
    expected.backward(to_torch(seed))
    assert p.grad_fn == "attention_scores"
    assert_close_torch(p, expected)
    assert_close_torch(x.grad, ref.grad)


def test_attention_double_precision(lunar, gpu):
    # Scores rounded to float32 would leave errors near 1e-8 in the weights.
    lunar.use_gpu(warmup=False)
    scores, seed = np.random.default_rng(42).normal(size=(2, 1, 2, 4, 5))
    x = lunar.Tensor(scores, dtype="float64", requires_grad=True)
    p = ScaledDotProductAttention()._scores(x, 0.5, None, None)
    p.backward(gpu.asarray(seed))
    ref = to_torch(scores, requires_grad=True)
    expected = (ref * 0.5).softmax(-1)
    expected.backward(to_torch(seed))
    assert p.grad_fn == "attention_scores"
    assert_close_torch(p, expected, rtol=1e-12, atol=1e-14)
    assert_close_torch(x.grad, ref.grad, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("enabled", [False, True])
def test_attention_ignores_gradients_of_masked_keys(lunar, gpu, enabled):
    # A masked weight is a constant zero, so even a NaN gradient there has no effect.
    lunar.use_gpu(warmup=False)
    scores, seed = np.random.default_rng(42).normal(size=(2, 1, 2, 5, 5))
    keep = np.tri(5, dtype=bool)
    x = lunar.Tensor(scores, dtype="float64", requires_grad=True)
    with lunar.custom_kernels(enabled):
        p = ScaledDotProductAttention()._scores(x, 0.5, gpu.asarray(keep), None)
    p.backward(gpu.asarray(np.where(keep, seed, np.nan)))
    ref = to_torch(scores, requires_grad=True)
    expected = (ref * 0.5).masked_fill(~torch.from_numpy(keep), -torch.inf).softmax(-1)
    expected.backward(to_torch(np.where(keep, seed, 0)))
    assert_close_torch(x.grad, ref.grad)
