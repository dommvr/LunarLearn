"""Normalization axes, affine parameters and gradients against CPU PyTorch."""

from contextlib import nullcontext
from functools import partial

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor.utils import checkpoint
from lunarlearn.nn.layers import BatchNorm1D, BatchNorm2D, GroupNorm, InstanceNorm, LayerNorm, RMSNorm
from lunarlearn.nn.regularizers import Activity
from tests.helpers import assert_close_torch, check_grad, to_torch

_EPS = 0.013
_INSTANCE = (torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d)
_SPATIAL = [(5,), (3, 5), (3, 2, 5)]

# Factories take epsilon at construction so the backend may change before first use.
_TUPLE = partial(LayerNorm, axis=(2, 3))
_LAYER = partial(LayerNorm, axis=-1)
_GROUP = partial(GroupNorm, 2)
_RMS = partial(RMSNorm, (4,))
_CASES = [
    pytest.param(LayerNorm, (3, 4), (5, 4), id="default"),
    pytest.param(_LAYER, (3, 4), (1, 4), id="last"),
    pytest.param(_TUPLE, (3, 2, 4), (5, 2, 4), id="tuple"),
    pytest.param(_RMS, (3, 4), (5, 4), id="rms-vector"),
    pytest.param(partial(RMSNorm, (2, 4)), (3, 2, 4), (5, 2, 4), id="rms-matrix"),
]
for _rank, _dims in enumerate(_SPATIAL, 1):
    for _name, _make in [("group", _GROUP), ("instance", partial(InstanceNorm, _rank))]:
        _CASES.append(pytest.param(
            _make, (4, *_dims), (4, *(n + 1 for n in _dims)), id=f"{_name}-{_rank}d",
        ))

# Keep C equal to H here to isolate backend and parameter settings from channel selection.
_SMALL = [_LAYER, _GROUP, partial(InstanceNorm, 2), _RMS]
_NAMES = ["layer", "group", "instance", "rms"]
_SHAPE = (2, 4, 4, 4)


def _reference(make, shape):
    if make is _GROUP:
        ref = torch.nn.GroupNorm(2, 4, eps=_EPS)
    elif isinstance(make, partial) and make.func is InstanceNorm:
        ref = _INSTANCE[len(shape) - 3](4, affine=True, eps=_EPS)
    elif isinstance(make, partial) and make.func is RMSNorm:
        ref = torch.nn.RMSNorm(make.args[0], eps=_EPS)
    else:
        ref = torch.nn.LayerNorm(shape[-2:] if make is _TUPLE else shape[-1:], eps=_EPS)
    return ref.double() if backend.DTYPE == np.float64 else ref.float()


def _values(shape, seed=42):
    return np.random.default_rng(seed).normal(size=shape).astype(backend.DTYPE)


def _parameters(layer, ref):
    yield layer.W, ref.weight
    if not isinstance(layer, RMSNorm):
        yield layer.b, ref.bias


def _set_affine(layer, ref):
    with torch.no_grad():
        for seed, (param, target) in enumerate(_parameters(layer, ref)):
            values = _values(target.shape, seed)
            param.data[...] = backend.xp.asarray(values).reshape(param.shape)
            target.copy_(to_torch(values))


def _check(layer, ref, values, mixed=False):
    layer.zero_grad()
    ref.zero_grad()
    upstream = _values(values.shape, 23)
    if mixed:
        # Compare with FP32 arithmetic on exactly the same FP16 inputs and cotangents.
        values = values.astype(np.float16).astype(np.float32)
        upstream = upstream.astype(np.float16).astype(np.float32)
    x = Tensor(values, requires_grad=True, dtype="float16" if mixed else backend.DTYPE)
    tx = to_torch(values, requires_grad=True)
    with amp.autocast() if mixed else nullcontext():
        actual = layer(x)
    expected = ref(tx)
    tol = dict(rtol=5e-3, atol=5e-3) if mixed else {}
    assert_close_torch(actual, expected, **tol)
    actual.backward(backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad, **tol)
    arrays = [actual.data, x.grad]
    for param, target in _parameters(layer, ref):
        assert param.data.size == target.numel()
        assert_close_torch(param.grad.reshape(-1), target.grad.flatten(), **tol)
        arrays.extend([param.data, param.grad])
    for array in arrays:
        assert isinstance(array, backend.xp.ndarray)
        if not mixed:
            assert array.dtype == backend.DTYPE
    return actual, x.grad


@pytest.mark.parametrize("make, first, second", _CASES)
def test_forward_backward(lunar, make, first, second):
    layer = make(epsilon=_EPS)
    ref = _reference(make, (2, *first))
    _check(layer, ref, _values((2, *first)))
    _set_affine(layer, ref)
    _check(layer, ref, _values((1, *second), 7))


@pytest.mark.parametrize("make, first, second", _CASES)
def test_lazy_state(lunar, make, first, second):
    layer = make(epsilon=_EPS)
    layer(Tensor(_values((2, *first))))
    ref = _reference(make, (2, *first))
    _set_affine(layer, ref)
    restored = make(epsilon=_EPS)
    restored.load_state_dict(layer.state_dict())
    assert restored.W is None
    values = _values((1, *second), 7)
    assert_close_torch(restored(Tensor(values)), ref(to_torch(values)))


def test_default_position_independence(lunar):
    layer = LayerNorm()
    values = _values((2, 3, 4))
    before = layer(Tensor(values)).data.copy()
    values[:, [0, 2]] += 20
    np.testing.assert_array_equal(layer(Tensor(values)).data[:, 1], before[:, 1])


def test_default_weight_and_sequence_length(lunar):
    layer = LayerNorm()
    layer(Tensor(_values((2, 3, 4))))
    assert layer.W.shape == layer.b.shape == (4,)
    values = _values((1, 7, 4))
    ref = torch.nn.LayerNorm(4, eps=1e-5).double()
    assert_close_torch(layer(Tensor(values)), ref(to_torch(values)))


def test_non_trailing_axis(lunar):
    # Move the selected axis to the end for PyTorch and undo the permutation.
    layer = LayerNorm(axis=1, epsilon=_EPS)
    values = _values((2, 3, 4))
    layer(Tensor(values))
    ref = torch.nn.LayerNorm(3, eps=_EPS).double()
    _set_affine(layer, ref)
    x = Tensor(values, requires_grad=True)
    tx = to_torch(values, requires_grad=True)
    actual = layer(x)
    expected = ref(tx.transpose(1, 2)).transpose(1, 2)
    assert_close_torch(actual, expected)
    upstream = _values(values.shape, 8)
    actual.backward(upstream)
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad)
    for param, target in _parameters(layer, ref):
        assert_close_torch(param.grad.reshape(-1), target.grad)


@pytest.mark.parametrize("axis, normalized, second", [
    (None, (3, 2, 4), (1, 3, 2, 4)),
    ((-2, -1), (2, 4), (1, 5, 2, 4)),
], ids=["none", "negative-tuple"])
def test_explicit_axes(lunar, axis, normalized, second):
    # D-073: axis=None keeps all non-batch axes, and negative axes count from the end.
    layer = LayerNorm(axis=axis, epsilon=_EPS)
    ref = torch.nn.LayerNorm(normalized, eps=_EPS).double()
    _check(layer, ref, _values((2, 3, 2, 4)))
    assert layer.W.shape == layer.b.shape == normalized
    _set_affine(layer, ref)
    _check(layer, ref, _values(second, 7))


@pytest.mark.parametrize("spatial", _SPATIAL)
# K-363 masks K-293 on the InstanceNorm call.
def test_one_group_per_channel(lunar, spatial):
    x = Tensor(_values((2, 4, *spatial)))
    group = GroupNorm(4, epsilon=_EPS)
    instance = InstanceNorm(len(spatial), epsilon=_EPS)
    assert_close_torch(group(x), instance(x))


def test_indivisible_channels(lunar):
    with pytest.raises(ValueError):
        torch.nn.GroupNorm(3, 4, eps=_EPS)
    # Check initialization to exclude an accidental ValueError from reshape.
    with pytest.raises(ValueError):
        GroupNorm(3).initialize((4, 6, 5))


def test_rms_keeps_weight(lunar):
    layer = RMSNorm((4,), epsilon=_EPS)
    values = _values((2, 4))
    layer(Tensor(values))
    weight = layer.W
    weight.data[...] = -2
    layer(Tensor(values))
    assert layer.W is weight
    np.testing.assert_array_equal(layer.W.data, -2)


@pytest.mark.parametrize("scale", [0.0, 1e-3])
def test_rms_epsilon(lunar, scale):
    layer = RMSNorm((4,), epsilon=_EPS)
    ref = torch.nn.RMSNorm(4, eps=_EPS).double()
    _check(layer, ref, scale * _values((2, 4)))


@pytest.mark.parametrize("make", _SMALL, ids=_NAMES)
def test_parameter_settings(lunar, make):
    layer = make()
    layer.set_param("W", frozen=True, decay_exempt=True, lr_scale=0.25)
    if not isinstance(layer, RMSNorm):
        layer.set_param("b", frozen=True, decay_exempt=True, lr_scale=0.5)
    layer(Tensor(_values(_SHAPE)))
    assert layer.W.frozen and layer.W.decay_exempt and layer.W.lr_scale == 0.25
    if not isinstance(layer, RMSNorm):
        assert layer.b.frozen and layer.b.decay_exempt and layer.b.lr_scale == 0.5


# RMSNorm ignores epsilon entirely (K-364), masking the stale dtype (K-438).
@pytest.mark.parametrize("make", [
    *(pytest.param(make) for make in _SMALL[:-1]),
    pytest.param(_RMS),
], ids=_NAMES)
def test_dtype_change(lunar, make):
    layer = make(epsilon=_EPS)
    lunar.set_dtype("float32")
    _check(layer, _reference(make, _SHAPE), _values(_SHAPE))


@pytest.mark.gpu
@pytest.mark.parametrize("make", [*_SMALL[:-1], pytest.param(_RMS)], ids=_NAMES)
@pytest.mark.parametrize("mode", ["train", "eval", "autocast"])
def test_gpu(lunar, gpu, monkeypatch, make, mode):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_dtype("float32")
    layer = make(epsilon=_EPS)
    if mode == "eval":
        layer.eval()
    lunar.use_gpu(warmup=False)
    mixed = mode == "autocast"
    lunar.set_mixed_precision(mixed)
    ref = _reference(make, _SHAPE)
    _check(layer, ref, _values(_SHAPE), mixed)
    _set_affine(layer, ref)
    _check(layer, ref, _values(_SHAPE, 7), mixed)


@pytest.mark.parametrize("size", [1, 6])
@pytest.mark.parametrize("make, axis", [
    (_LAYER, -1), (partial(GroupNorm, 1), 1), (partial(InstanceNorm, 2), 1), (_RMS, -1),
], ids=_NAMES)
def test_changed_size(lunar, make, axis, size):
    layer = make()
    shape = [2, 3, 4] if axis == -1 else [2, 4, 3, 5]
    layer(Tensor(_values(shape)))
    shape[axis] = size
    with pytest.raises(ValueError) as error:
        layer(Tensor(_values(shape)))
    assert type(layer).__name__ in str(error.value)
    assert "4" in str(error.value) and str(size) in str(error.value)


@pytest.mark.gpu
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
@pytest.mark.parametrize("make, reference, shape, high", [
    (LayerNorm, partial(torch.nn.LayerNorm, 512), (2, 3, 512), 300),
    (_GROUP, partial(torch.nn.GroupNorm, 2, 4), (2, 4, 16, 16), 300),
    (partial(InstanceNorm, 2), partial(torch.nn.InstanceNorm2d, 4, affine=True), (2, 4, 16, 32), 300),
    (partial(RMSNorm, 512), partial(torch.nn.RMSNorm, 512), (2, 3, 512), 100),
], ids=_NAMES)
def test_autocast_range(lunar, gpu, monkeypatch, make, reference, shape, high, large):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    # Each statistic uses 512 samples. Small inputs stress backward, large ones forward.
    values = (high if large else 1e-3) * _values(shape)
    result, grad = _check(make(), reference(eps=1e-5).float(), values, mixed=True)
    assert gpu.isfinite(grad).all()
    assert result.dtype == backend.DTYPE
    assert grad.dtype == np.float16


@pytest.mark.gpu
@pytest.mark.parametrize("make", _SMALL, ids=_NAMES)
def test_autocast_affine(lunar, gpu, monkeypatch, make):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_dtype("float32")
    lunar.use_gpu(warmup=False)
    lunar.set_mixed_precision(True)
    layer, ref = make(epsilon=_EPS), _reference(make, _SHAPE)
    layer(Tensor(_values(_SHAPE)))
    # Random W and b are inexact in float16, unlike the defaults 1 and 0.
    _set_affine(layer, ref)
    values = _values(_SHAPE, 7).astype(np.float16).astype(np.float32)
    upstream = _values(_SHAPE, 23).astype(np.float16).astype(np.float32)
    x = Tensor(values, dtype="float16", requires_grad=True)
    tx = to_torch(values, requires_grad=True)
    with amp.autocast():
        actual = layer(x)
        # The layer's float32 scope must end with the layer.
        assert amp.STATE.enabled
    assert amp.scale_loss(Tensor([1.0], dtype="float32")).data.item() == amp.STATE.scaler.scale
    expected = ref(tx)
    # Float32 tolerances: the affine transform must not round W or b to float16.
    assert_close_torch(actual, expected)
    actual.backward(gpu.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad, rtol=5e-3, atol=5e-3)
    for param, target in _parameters(layer, ref):
        assert param.data.dtype == np.float32
        assert_close_torch(param.grad.reshape(-1), target.grad.flatten())


@pytest.mark.parametrize("size", [1, 6])
@pytest.mark.parametrize("make", [_TUPLE, partial(RMSNorm, (4, 5))], ids=["layer-tuple", "rms-matrix"])
def test_changed_leading_size(lunar, make, size):
    # Axis 2 is learned but not last, so checking only the last size would let 1 broadcast.
    layer = make()
    shape = [2, 3, 4, 5]
    layer(Tensor(_values(shape)))
    shape[2] = size
    with pytest.raises(ValueError) as error:
        layer(Tensor(_values(shape)))
    assert type(layer).__name__ in str(error.value)
    assert "4" in str(error.value) and str(size) in str(error.value)


def _check_input_hook(lunar, monkeypatch, make, training=True):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_dtype("float32")
    lunar.use_gpu(warmup=False)
    lunar.set_mixed_precision(True)
    values = np.random.randn(*_SHAPE).astype(np.float16)
    grad = backend.xp.asarray(np.random.randn(*_SHAPE), dtype=backend.DTYPE)

    def run(mixed, hooked):
        layer = make()
        if not training:
            layer.eval()
        seen = []

        def halve(out):
            seen.append(out.grad_fn)
            return out * 0.5

        x = Tensor(values, dtype=backend.xp.float16 if mixed else backend.DTYPE, requires_grad=True)
        if hooked:
            x.register_activation_hook(halve)
        with amp.autocast(enabled=mixed):
            out = layer(x)
        assert out.dtype == backend.DTYPE
        out.backward(grad)
        return seen, out.data, x.grad

    _, plain, dx = run(False, False)
    ops, expected, expected_dx = run(False, True)
    assert ops
    assert not backend.xp.allclose(expected, plain)
    assert not backend.xp.allclose(expected_dx, dx)
    actual_ops, actual, actual_dx = run(True, True)
    assert actual_ops == ops
    assert_close_torch(actual, expected)
    assert_close_torch(actual_dx, expected_dx.astype(values.dtype))


@pytest.mark.gpu
@pytest.mark.parametrize("make", _SMALL, ids=_NAMES)
def test_autocast_input_hook(lunar, gpu, monkeypatch, make):
    _check_input_hook(lunar, monkeypatch, make)


# ======================================================
# LayerNorm over any axes, against torch.nn.functional.layer_norm
# ======================================================
_AXES = [-1, 1, None, (1,), (2, 3), (1, 3), (3, 1), (-3, -1), 0, (0, 2), (0, 1, 2, 3)]
_AXES_SHAPE = (2, 3, 2, 4)


def _torch_layer_norm(tx, tw, tb, axis):
    """Move the normalized axes to the end, where PyTorch expects them, and back."""
    axes = range(1, tx.ndim) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    axes = sorted(a % tx.ndim for a in axes)
    last = list(range(tx.ndim - len(axes), tx.ndim))
    shape = [tx.shape[a] for a in axes]
    out = torch.nn.functional.layer_norm(tx.movedim(axes, last), shape, tw.reshape(shape), tb.reshape(shape), _EPS)
    return out.movedim(last, axes)


@pytest.mark.parametrize("axis", _AXES, ids=str)
@pytest.mark.parametrize("mode", [
    "cpu-float64", "cpu-float32",
    *(pytest.param(mode, marks=pytest.mark.gpu) for mode in ("gpu-float32", "gpu-amp")),
])
def test_layer_axes_match_torch(lunar, monkeypatch, axis, mode):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    device, dtype = mode.split("-")
    mixed = dtype == "amp"
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32" if mixed else dtype)
    lunar.set_mixed_precision(mixed)
    layer = LayerNorm(axis=axis, epsilon=_EPS)
    # An offset and a scale per feature tell the axes apart.
    values = _values(_AXES_SHAPE) * np.arange(1, 5) + np.arange(3).reshape(3, 1, 1)
    values = values.astype(np.float16 if mixed else backend.DTYPE)
    layer(Tensor(values))
    rng = np.random.default_rng(5)
    for param in (layer.W, layer.b):
        param.data[...] = backend.xp.asarray(rng.normal(size=param.shape))
    x = Tensor(values, dtype=values.dtype, requires_grad=True)
    tx = to_torch(values.astype(backend.DTYPE), requires_grad=True)
    tw, tb = (to_torch(p.data, requires_grad=True) for p in (layer.W, layer.b))
    with amp.autocast(enabled=mixed):
        out = layer(x)
    expected = _torch_layer_norm(tx, tw, tb, axis)
    upstream = rng.normal(size=values.shape).astype(backend.DTYPE)
    out.backward(backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert out.dtype == backend.DTYPE
    assert_close_torch(out, expected)
    assert x.grad.dtype == values.dtype
    # The gradient of a float16 input is rounded to float16 once.
    assert_close_torch(x.grad, tx.grad, **(dict(rtol=1e-3, atol=1e-5) if mixed else {}))
    for param, target in ((layer.W, tw), (layer.b, tb)):
        assert param.grad.dtype == backend.DTYPE
        assert_close_torch(param.grad, target.grad)


@pytest.mark.parametrize("axis", _AXES, ids=str)
def test_layer_axes_check_grad(lunar, axis):
    layer = LayerNorm(axis=axis, epsilon=_EPS)
    values = _values(_AXES_SHAPE)
    layer(Tensor(values))

    def forward(x, W, b):
        layer.W.master, layer.b.master = W, b
        return layer(x)

    check_grad(forward, [values, _values(layer.W.shape, 1), _values(layer.b.shape, 2)])


@pytest.mark.parametrize("offset", [0.0, 3.0])
def test_layer_constant_input(lunar, offset):
    # With zero variance only epsilon keeps the division finite.
    layer = LayerNorm(epsilon=_EPS)
    _check(layer, torch.nn.LayerNorm(4, eps=_EPS).double(), np.full((2, 3, 4), offset))


# ======================================================
# LayerNorm and BatchNorm as operations of the autograd graph
# ======================================================
_NORMS = {
    "layer": (LayerNorm, (4, 3), True),
    "layer-tuple": (partial(LayerNorm, axis=(1, 3)), (2, 3, 2, 4), True),
    "batch-train": (BatchNorm1D, (4, 3), True),
    "batch-eval": (BatchNorm1D, (4, 3), False),
    "batch2d-train": (BatchNorm2D, (3, 2, 2, 3), True),
    "batch2d-eval": (BatchNorm2D, (3, 2, 2, 3), False),
}


@pytest.fixture(params=_NORMS)
def norm(request, lunar):
    """Yield a layer with random weights and statistics, its input and the same layer in torch."""
    make, shape, training = _NORMS[request.param]
    layer = make(epsilon=_EPS)
    values = _values(shape) * 2 + 0.5
    layer(Tensor(values))
    for seed, param in enumerate((layer.W, layer.b)):
        param.data[...] = _values(param.shape, seed)
    if not training:
        layer.eval()

    def reference(tx, tw, tb):
        if isinstance(layer, LayerNorm):
            return _torch_layer_norm(tx, tw, tb, layer.axis)
        stats = (None, None) if training else (to_torch(v.reshape(-1)) for v in (layer.running_mean, layer.running_var))
        return torch.nn.functional.batch_norm(tx, *stats, tw.reshape(-1), tb.reshape(-1), training, eps=_EPS)

    return layer, values, reference


def _torch_operands(layer, values):
    return [to_torch(v, requires_grad=True) for v in (values, layer.W.data, layer.b.data)]


@pytest.mark.parametrize("tracked", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 1, 1)], ids=str)
def test_norm_partial_tracking(norm, tracked):
    layer, values, reference = norm
    targets = _torch_operands(layer, values)
    x = Tensor(values, requires_grad=bool(tracked[0]))
    layer.W.requires_grad, layer.b.requires_grad = map(bool, tracked[1:])
    upstream = _values(values.shape, 9)
    layer(x).backward(upstream)
    reference(*targets).backward(to_torch(upstream))
    for tensor, target, flag in zip((x, layer.W, layer.b), targets, tracked, strict=True):
        if flag:
            assert_close_torch(tensor.grad, target.grad)
        else:
            assert tensor.grad is None


def test_norm_without_gradients_builds_no_graph(norm):
    layer, values, reference = norm
    with backend.no_grad():
        out = layer(Tensor(values, requires_grad=True))
    assert not out.requires_grad and not out._prev
    assert_close_torch(out, reference(*_torch_operands(layer, values)))


def test_norm_backward_twice(norm):
    """The backward rule only reads its saved arrays, the upstream gradient and the input."""
    layer, values, reference = norm
    targets = _torch_operands(layer, values)
    x = Tensor(values, requires_grad=True)
    out = layer(x)
    upstream = _values(values.shape, 9)
    result, given = out.data.copy(), upstream.copy()
    for _ in range(2):
        out.backward(upstream, retain_graph=True)
    np.testing.assert_array_equal(x.data, values)
    np.testing.assert_array_equal(upstream, given)
    np.testing.assert_array_equal(out.data, result)
    (2 * reference(*targets)).backward(to_torch(upstream))
    for tensor, target in zip((x, layer.W, layer.b), targets, strict=True):
        assert_close_torch(tensor.grad, target.grad)


def test_norm_input_hook(norm):
    layer, values, _ = norm
    plain = layer(Tensor(values))
    seen = []
    x = Tensor(values, requires_grad=True)
    x.register_activation_hook(seen.append)
    np.testing.assert_array_equal(layer(x).data, plain.data)
    assert seen


def test_norm_is_one_operation(norm):
    """The graph has one node between the input and the result, so a hook runs once, on the result."""
    layer, values, _ = norm
    plain = layer(Tensor(values))
    seen = []

    def halve(out):
        seen.append(out)
        return out * 0.5

    x = Tensor(values, requires_grad=True)
    x.register_activation_hook(halve)
    np.testing.assert_array_equal(layer(x).data, plain.data * 0.5)
    assert len(seen) == 1
    assert seen[0]._prev == (x, layer.W.compute, layer.b.compute)


@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpoint"])
@pytest.mark.parametrize("position", [0, 1, 2], ids=["Z", "W", "b"])
def test_norm_operand_hook_matches_torch(norm, position, checkpointed):
    """A hook on the input, the scale or the shift replaces the layer output once, and gradients pass through it."""
    layer, values, reference = norm
    targets = _torch_operands(layer, values)
    x = Tensor(values, requires_grad=True)
    seen = []

    def square(out):
        seen.append(out.shape)
        return out * out

    (x, layer.W, layer.b)[position].register_activation_hook(square)
    upstream = _values(values.shape, 9)
    out = checkpoint(layer, x) if checkpointed else layer(x)
    assert seen == [values.shape]
    out.backward(upstream)
    # Recomputation repeats the forward pass together with its hooks.
    assert seen == [values.shape] * (1 + checkpointed)
    expected = reference(*targets).square()
    expected.backward(to_torch(upstream))
    assert_close_torch(out, expected)
    for tensor, target in zip((x, layer.W, layer.b), targets, strict=True):
        assert_close_torch(tensor.grad, target.grad)


def test_norm_weight_normalization(norm):
    """to_compute applies the parametrization of W, and its gradient reaches the master weight."""
    layer, values, reference = norm
    tx, tw, tb = _torch_operands(layer, values)
    layer.W.normalization = lambda W: W * W
    x = Tensor(values, requires_grad=True)
    upstream = _values(values.shape, 9)
    out = layer(x)
    out.backward(upstream)
    expected = reference(tx, tw * tw, tb)
    expected.backward(to_torch(upstream))
    assert_close_torch(out, expected)
    for tensor, target in zip((x, layer.W, layer.b), (tx, tw, tb), strict=True):
        assert_close_torch(tensor.grad, target.grad)


@pytest.mark.parametrize("mode", ["l1", "l2"])
def test_norm_activity_penalty(norm, mode):
    layer, values, reference = norm
    layer.activity_regularizer = Activity(0.7, mode=mode)
    targets = _torch_operands(layer, values)
    x = Tensor(values, requires_grad=True)
    upstream = _values(values.shape, 9)
    loss = (layer(x) * Tensor(upstream)).sum()
    penalties = layer.pop_activity_penalties()
    assert len(penalties) == layer.training
    for penalty in penalties:
        loss = loss + penalty
    out = reference(*targets)
    expected = (out * to_torch(upstream)).sum()
    if layer.training:
        expected = expected + 0.7 * (out.abs() if mode == "l1" else out.square()).mean()
    loss.backward()
    expected.backward()
    assert_close_torch(loss, expected)
    for tensor, target in zip((x, layer.W, layer.b), targets, strict=True):
        assert_close_torch(tensor.grad, target.grad)


def test_norm_in_checkpoint(norm):
    layer, values, reference = norm
    targets = _torch_operands(layer, values)
    x = Tensor(values, requires_grad=True)
    upstream = _values(values.shape, 9)
    out = checkpoint(lambda t: ops.tanh(layer(t * 2)), x)
    out.backward(upstream)
    tx, tw, tb = targets
    expected = reference(tx * 2, tw, tb).tanh()
    expected.backward(to_torch(upstream))
    assert_close_torch(out, expected)
    for tensor, target in zip((x, layer.W, layer.b), targets, strict=True):
        assert_close_torch(tensor.grad, target.grad)


@pytest.mark.parametrize("input_dtype, dtype", [
    ("float32", "float64"), ("float64", "float32"), ("int64", "float64"), ("int64", "float32"),
])
def test_norm_input_dtype(norm, lunar, input_dtype, dtype):
    """Without autocast the result has the wider dtype of the input and the weights."""
    layer, values, reference = norm
    values = (values * 4).round() if input_dtype == "int64" else values
    lunar.set_dtype(dtype)
    moved = type(layer)(epsilon=_EPS, **({"axis": layer.axis} if isinstance(layer, LayerNorm) else {}))
    # Buffers keep the dtype of the snapshot, so convert them like the weights.
    moved.load_state_dict({
        name: value.astype(dtype) if name.startswith("running") else value
        for name, value in layer.state_dict().items()
    })
    out = moved(Tensor(values, dtype=input_dtype))
    wide = "float64" in (input_dtype, dtype)
    assert out.dtype == ("float64" if wide else "float32")
    assert_close_torch(out, reference(*(t.detach() for t in _torch_operands(layer, values))), rtol=1e-4, atol=1e-5)
