"""Channel-wise BatchNorm against CPU PyTorch, including persistent statistics."""

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm, BatchNorm1D, BatchNorm2D, BatchNorm3D, Conv2D, Dense, Flatten, ReLU
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from tests.helpers import assert_close_torch, check_grad, to_torch

_SPATIAL = {
    BatchNorm1D: (5,),
    BatchNorm2D: (2, 5),
    BatchNorm3D: (2, 4, 5),
}
_TORCH = {
    BatchNorm1D: torch.nn.BatchNorm1d,
    BatchNorm2D: torch.nn.BatchNorm2d,
    BatchNorm3D: torch.nn.BatchNorm3d,
}
_MATRIX = pytest.param(BatchNorm1D, ())
_CASES = [_MATRIX, *_SPATIAL.items()]
_MOMENTUM = 0.73
_EPS = 0.002
_STATS = ("running_mean", "running_var")


def _batch(spatial, step=0, size=4):
    rng = np.random.default_rng(42 + step)
    shape = (1, 3, *([1] * len(spatial)))
    scale = np.array([0.3, 1.2, 2.5]).reshape(shape)
    shift = np.array([-2.0, 0.1, 4.0]).reshape(shape)
    noise = rng.normal(size=(size, 3, *spatial))
    return (shift + step + scale * (1 + step) * noise).astype(backend.DTYPE)


def _pair(cls, spatial):
    layer = cls(momentum=_MOMENTUM, epsilon=_EPS)
    layer.initialize((3, *spatial))
    dtype = torch.float64 if backend.DTYPE == np.float64 else torch.float32
    ref = _TORCH[cls](3, eps=_EPS, momentum=1 - _MOMENTUM, dtype=dtype)
    with torch.no_grad():
        for param, target, values in (
            (layer.W, ref.weight, [-1.5, 0.4, 2.0]),
            (layer.b, ref.bias, [0.2, -0.5, 1.1]),
        ):
            param.data[...] = backend.xp.asarray(values).reshape(param.shape)
            target.copy_(torch.tensor(values, dtype=dtype))
    return layer, ref


def _check_gradients(layer, ref, values):
    xp = backend.xp
    layer.zero_grad()
    ref.zero_grad()
    x = Tensor(values, requires_grad=True)
    tx = to_torch(values, requires_grad=True)
    actual = layer(x)
    expected = ref(tx)
    assert_close_torch(actual, expected)
    # A constant upstream would hide a detached variance in training.
    upstream = np.random.default_rng(11).normal(size=values.shape).astype(values.dtype)
    actual.backward(xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad)
    assert_close_torch(layer.W.grad.reshape(-1), ref.weight.grad)
    assert_close_torch(layer.b.grad.reshape(-1), ref.bias.grad)
    for array in (actual.data, x.grad, layer.W.data, layer.b.data, layer.W.grad, layer.b.grad):
        assert isinstance(array, xp.ndarray)
        assert array.dtype == backend.DTYPE


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_training(lunar, cls, spatial):
    layer, ref = _pair(cls, spatial)
    _check_gradients(layer, ref, _batch(spatial))
    changed = tuple(n + 1 for n in spatial)
    _check_gradients(layer, ref, _batch(changed, step=1, size=2))


# For matrices K-292 masks K-362 on running_var.
@pytest.mark.parametrize("name", [
    "running_mean",
    pytest.param("running_var"),
])
@pytest.mark.parametrize("cls, spatial", _CASES)
def test_running_statistics(lunar, cls, spatial, name):
    layer, ref = _pair(cls, spatial)
    for step in range(5):
        values = _batch(spatial, step, size=step + 2)
        layer(Tensor(values))
        ref(to_torch(values))
    assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_train_eval_train(lunar, cls, spatial):
    layer, ref = _pair(cls, spatial)
    layer(Tensor(_batch(spatial)))
    saved = {name: getattr(layer, name).copy() for name in _STATS}
    # Isolate evaluation from the estimator used to update running_var.
    for name, value in saved.items():
        getattr(ref, name).copy_(to_torch(value.reshape(-1)))
    layer.eval()
    ref.eval()
    _check_gradients(layer, ref, _batch(spatial, step=2, size=1))
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(layer, name), value)
    layer.train()
    ref.train()
    _check_gradients(layer, ref, _batch(spatial, step=3))
    assert_close_torch(layer.running_mean.reshape(-1), ref.running_mean)
    assert not np.array_equal(layer.running_var, saved["running_var"])


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_lazy_state(lunar, cls, spatial):
    layer, ref = _pair(cls, spatial)
    _check_gradients(layer, ref, _batch(spatial))
    assert {id(p) for p in layer.parameters()} == {id(layer.W), id(layer.b)}
    state = layer.state_dict()
    for name in _STATS:
        value = getattr(layer, name)
        assert getattr(value, "grad", None) is None
        assert not getattr(value, "requires_grad", False)
        np.testing.assert_array_equal(state[name], value)
    restored = cls(momentum=_MOMENTUM, epsilon=_EPS)
    restored.load_state_dict(state)
    assert restored.W is None
    restored.eval()
    layer.eval()
    x = Tensor(_batch(spatial, step=1))
    assert_close_torch(restored(x), layer(x))
    for name in _STATS:
        np.testing.assert_array_equal(getattr(restored, name), state[name])


@pytest.mark.parametrize("cls, spatial", [(BatchNorm1D, ()), *_SPATIAL.items()])
def test_output_shape(lunar, cls, spatial):
    layer = cls()
    layer.initialize((3, *spatial))
    assert layer.output_shape == (3, *spatial)


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_summary(lunar, cls, spatial):
    summary = Sequential(cls()).summary(input_shape=(3, *spatial), as_dict=True)
    assert tuple(summary["layers"][-1]["output_shape"]) == (1, 3, *spatial)


@pytest.mark.parametrize("cls", [BatchNorm, *_SPATIAL])
def test_defaults(lunar, cls):
    layer = BatchNorm(ndim=2) if cls is BatchNorm else cls()
    assert layer.momentum == 0.9
    assert layer.epsilon == 1e-5
    spatial = _SPATIAL.get(cls, (2, 5))
    ref = _TORCH.get(cls, torch.nn.BatchNorm2d)(3).double()
    values = _batch(spatial) * 0.001
    assert_close_torch(layer(Tensor(values)), ref(to_torch(values)))


@pytest.mark.parametrize("cls", [
    BatchNorm,
    *(pytest.param(cls) for cls in _SPATIAL),
])
def test_zero_init(lunar, cls):
    layer = BatchNorm(ndim=2, zero_init=True) if cls is BatchNorm else cls(zero_init=True)
    out = layer(Tensor(_batch(_SPATIAL.get(cls, (2, 5)))))
    np.testing.assert_array_equal(layer.W.data, 0)
    np.testing.assert_array_equal(out.data, 0)


@pytest.mark.parametrize("cls", _SPATIAL)
def test_parameter_settings(lunar, cls):
    layer = cls()
    layer.set_param("W", frozen=True, lr_scale=0.25)
    layer.set_param("b", decay_exempt=True, lr_scale=0.5)
    layer.initialize((3, *_SPATIAL[cls]))
    assert layer.W.frozen and layer.W.lr_scale == 0.25
    assert layer.b.decay_exempt and layer.b.lr_scale == 0.5


@pytest.mark.parametrize("kwargs", [{"momentum": 0}, {"momentum": 1}, {"epsilon": 0}, {"epsilon": -1}])
def test_invalid_options(lunar, kwargs):
    with pytest.raises(ValueError):
        BatchNorm(ndim=1, **kwargs)


# K-292 masks missing singleton validation (K-437) for matrices.
@pytest.mark.parametrize("cls, spatial", [
    _MATRIX,
    *(pytest.param(cls, spatial)
      for cls, spatial in _SPATIAL.items()),
])
def test_single_value_per_channel(lunar, cls, spatial):
    values = _batch((1,) * len(spatial), size=1)
    with pytest.raises(ValueError):
        _TORCH[cls](3).double()(to_torch(values))
    with pytest.raises(ValueError) as error:
        cls()(Tensor(values))
    # NumPy's AxisError also inherits from ValueError.
    assert not isinstance(error.value, IndexError)


# Like torch.nn.BatchNorm1d, one BatchNorm1D accepts (N, C) and (N, C, L) in any order.
@pytest.mark.parametrize("first", [(), (5,)], ids=["matrix-first", "sequence-first"])
def test_matrix_and_sequence_share_one_layer(lunar, first):
    layer, ref = _pair(BatchNorm1D, first)
    other = (4,) if first == () else ()
    for step, spatial in enumerate((first, other, first)):
        _check_gradients(layer, ref, _batch(spatial, step))
    for name in _STATS:
        assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))
    layer.eval()
    ref.eval()
    for step, spatial in enumerate((other, first), start=3):
        _check_gradients(layer, ref, _batch(spatial, step, size=2))


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_rejected_batch_keeps_statistics(lunar, cls, spatial):
    layer, ref = _pair(cls, spatial)
    values = _batch(spatial)
    layer(Tensor(values))
    ref(to_torch(values))
    single = _batch((1,) * len(spatial), step=1, size=1)
    with pytest.raises(ValueError):
        ref(to_torch(single))
    with pytest.raises(ValueError):
        layer(Tensor(single))
    for name in _STATS:
        assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))


@pytest.mark.gpu
@pytest.mark.parametrize("cls, spatial", _CASES)
def test_gpu_training(lunar, gpu, cls, spatial):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    layer, ref = _pair(cls, spatial)
    _check_gradients(layer, ref, _batch(spatial))


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _SPATIAL)
def test_device_round_trip(lunar, gpu, cls):
    layer = cls()
    layer(Tensor(_batch(_SPATIAL[cls])))
    saved = {name: getattr(layer, name).copy() for name in _STATS}
    for device in ("gpu", "cpu"):
        layer.to(device)
        for name, value in saved.items():
            moved = getattr(layer, name)
            assert backend.device_of(moved) == device
            np.testing.assert_array_equal(gpu.asnumpy(moved), value)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _SPATIAL)
def test_autocast(lunar, gpu, monkeypatch, cls):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    values = _batch(_SPATIAL[cls])
    baseline = cls()
    expected = baseline(Tensor(values))
    lunar.set_mixed_precision(True)
    layer = cls()
    with amp.autocast():
        actual = layer(Tensor(values, dtype="float16"))
    assert actual.device == "gpu"
    assert_close_torch(actual, expected, rtol=5e-3, atol=5e-3)
    for name in _STATS:
        value = getattr(layer, name)
        assert isinstance(value, gpu.ndarray) and value.dtype == np.float32
        assert_close_torch(value, getattr(baseline, name), rtol=5e-3, atol=5e-3)


@pytest.mark.slow
def test_overfits_one_batch(lunar):
    model = Sequential(Conv2D(6, 3), BatchNorm2D(), ReLU(), Flatten(), Dense(3))
    optimizer = SGD(learning_rate=0.1)
    loss = CrossEntropy()
    x = Tensor(np.random.default_rng(37).normal(size=(12, 2, 6, 7)))
    y = Tensor(np.arange(12) % 3, dtype="int64")
    for _ in range(60):
        model.zero_grad()
        loss(model(x), y).backward()
        optimizer.step(model.parameters())
    logits = model(x)
    assert loss(logits, y).item() < 0.05
    np.testing.assert_array_equal(logits.data.argmax(axis=1), y.data)


@pytest.mark.parametrize("cls", _SPATIAL)
def test_dtype_change(lunar, cls):
    layer = cls(momentum=_MOMENTUM, epsilon=_EPS)
    lunar.set_dtype("float32")
    ref = _TORCH[cls](3, eps=_EPS, momentum=1 - _MOMENTUM).float()
    _check_gradients(layer, ref, _batch(_SPATIAL[cls]))


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _SPATIAL)
@pytest.mark.parametrize("training", [True, False])
def test_construct_on_cpu_run_on_gpu(lunar, gpu, cls, training):
    layer = cls(momentum=_MOMENTUM, epsilon=_EPS)
    ref = _TORCH[cls](3, eps=_EPS, momentum=1 - _MOMENTUM).double()
    if not training:
        layer.eval()
        ref.eval()
    lunar.use_gpu(warmup=False)
    _check_gradients(layer, ref, _batch(_SPATIAL[cls]))
    for name in _STATS:
        value = getattr(layer, name)
        assert isinstance(value, gpu.ndarray)
        assert_close_torch(value.reshape(-1), getattr(ref, name))


@pytest.mark.parametrize("cls, spatial", [_MATRIX, (BatchNorm2D, (2, 5))])
def test_empty_batch(lunar, cls, spatial):
    layer, ref = _pair(cls, spatial)
    values = _batch(spatial)
    layer(Tensor(values))
    ref(to_torch(values))
    saved = {name: getattr(layer, name).copy() for name in _STATS}
    empty = _batch(spatial, size=0)
    assert_close_torch(layer(Tensor(empty)), ref(to_torch(empty)))
    for name in _STATS:
        np.testing.assert_array_equal(getattr(layer, name), saved[name])
        assert_close_torch(saved[name].reshape(-1), getattr(ref, name))


@pytest.mark.parametrize("cls, rank", [
    (BatchNorm1D, 1), (BatchNorm1D, 4),
    (BatchNorm2D, 2), (BatchNorm2D, 3), (BatchNorm2D, 5),
    (BatchNorm3D, 4), (BatchNorm3D, 6),
])
def test_wrong_rank(lunar, cls, rank):
    values = np.ones((3,) * rank)
    with pytest.raises(ValueError):
        _TORCH[cls](3).double()(to_torch(values))
    with pytest.raises(ValueError) as error:
        cls()(Tensor(values))
    assert str(rank) in str(error.value)


@pytest.mark.parametrize("cls", _SPATIAL)
@pytest.mark.parametrize("name, value", [
    ("momentum", -0.25), ("momentum", 1.25), ("epsilon", -0.125),
    ("momentum", "bad"), ("epsilon", "bad"),
])
def test_invalid_option_message(lunar, cls, name, value):
    with pytest.raises(ValueError) as error:
        cls(**{name: value})
    assert str(value) in str(error.value)


@pytest.mark.parametrize("cls", _SPATIAL)
@pytest.mark.parametrize("name", ["momentum", "epsilon"])
def test_numpy_scalar(lunar, cls, name):
    layer = cls(**{name: np.float32(0.9)})
    assert getattr(layer, name) == float(np.float32(0.9))


@pytest.mark.parametrize("cls", _SPATIAL)
@pytest.mark.parametrize("freeze", ["layer", "parameters", "module"])
def test_frozen_running_statistics(lunar, cls, freeze):
    layer = cls(momentum=_MOMENTUM, epsilon=_EPS)
    ref = _TORCH[cls](3, eps=_EPS, momentum=1 - _MOMENTUM).double().requires_grad_(False)
    if freeze == "layer":
        layer.frozen = True
    elif freeze == "parameters":
        for name in ("W", "b"):
            layer.set_param(name, frozen=True)
    else:
        layer.initialize((3, *_SPATIAL[cls]))
        layer.freeze()
    for step in range(3):
        if step == 2:
            layer.eval()
            ref.eval()
        values = _batch(_SPATIAL[cls], step)
        assert_close_torch(layer(Tensor(values)), ref(to_torch(values)))
        if freeze != "layer":
            assert layer.W.frozen and layer.b.frozen
        for name in _STATS:
            assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1e-3, 300])
def test_autocast_range(lunar, gpu, monkeypatch, scale):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    layer = BatchNorm1D()
    ref = torch.nn.BatchNorm1d(4, eps=1e-5).float()
    rng = np.random.default_rng(42)
    values = rng.normal(0, scale, (512, 4)).astype(np.float16).astype(np.float32)
    upstream = rng.normal(size=values.shape).astype(np.float16).astype(np.float32)
    x = Tensor(values, dtype="float16", requires_grad=True)
    tx = to_torch(values, requires_grad=True)
    with amp.autocast():
        actual = layer(x)
    expected = ref(tx)
    actual.backward(gpu.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert gpu.isfinite(x.grad).all()
    assert_close_torch(actual, expected, rtol=5e-5, atol=5e-6)
    assert_close_torch(x.grad, tx.grad, rtol=1e-3, atol=1e-4)
    assert actual.dtype == backend.DTYPE
    assert x.grad.dtype == x.dtype
    for name in _STATS:
        value = getattr(layer, name)
        assert value.dtype == np.float32
        assert_close_torch(value.reshape(-1), getattr(ref, name), rtol=5e-5, atol=5e-6)


@pytest.mark.gpu
def test_autocast_eval(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    layer = BatchNorm1D()
    layer.eval()
    ref = torch.nn.BatchNorm1d(3, eps=1e-5).float().eval()
    values = _batch(()).astype(np.float16).astype(np.float32)
    with amp.autocast():
        actual = layer(Tensor(values, dtype="float16"))
        assert amp.STATE.enabled
    loss = Tensor([1.0], dtype="float32")
    assert amp.scale_loss(loss).data.item() == amp.STATE.scaler.scale
    assert actual.dtype == backend.DTYPE
    assert_close_torch(actual, ref(to_torch(values)), rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("training", [True, False])
def test_autocast_affine(lunar, gpu, monkeypatch, training):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_dtype("float32")
    lunar.use_gpu(warmup=False)
    lunar.set_mixed_precision(True)
    spatial = _SPATIAL[BatchNorm2D]
    # W and b from _pair include 0.4, 0.2 and 1.1, which float16 cannot store exactly.
    layer, ref = _pair(BatchNorm2D, spatial)
    layer(Tensor(_batch(spatial, 1)))
    ref(to_torch(_batch(spatial, 1)))
    if not training:
        layer.eval()
        ref.eval()
    values = _batch(spatial).astype(np.float16).astype(np.float32)
    upstream = np.random.default_rng(11).normal(size=values.shape).astype(np.float16).astype(np.float32)
    x = Tensor(values, dtype="float16", requires_grad=True)
    tx = to_torch(values, requires_grad=True)
    with amp.autocast():
        actual = layer(x)
    expected = ref(tx)
    # Float32 tolerances: the affine transform must not round W or b to float16.
    assert_close_torch(actual, expected)
    actual.backward(gpu.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad, rtol=5e-3, atol=5e-3)
    assert_close_torch(layer.W.grad.reshape(-1), ref.weight.grad)
    assert_close_torch(layer.b.grad.reshape(-1), ref.bias.grad)
    for name in _STATS:
        assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))


@pytest.mark.gpu
@pytest.mark.parametrize("training", [True, False])
def test_batchnorm_autocast_input_hook(lunar, gpu, monkeypatch, training):
    from tests.nn.layers.test_normalization import _check_input_hook

    _check_input_hook(lunar, monkeypatch, BatchNorm2D, training)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("cls, spatial", _CASES)
def test_check_grad(lunar, cls, spatial, training):
    layer = cls(momentum=_MOMENTUM, epsilon=_EPS)
    spatial = tuple(min(n, 3) for n in spatial)
    layer(Tensor(_batch(spatial)))
    if not training:
        layer.eval()

    def forward(x, W, b):
        layer.W.master, layer.b.master = W, b
        return layer(x)

    shape = layer.W.shape
    W = np.reshape([-1.5, 0.4, 2.0], shape)
    b = np.reshape([0.2, -0.5, 1.1], shape)
    check_grad(forward, [_batch(spatial, step=1), W, b])


@pytest.mark.parametrize("cls, spatial", _CASES)
def test_statistics_can_change_before_backward(lunar, cls, spatial):
    """The running statistics are updated in place, also between an evaluation pass and its backward."""
    layer, ref = _pair(cls, spatial)
    values, upstream = _batch(spatial), _batch(spatial, step=4)
    x, tx = Tensor(values, requires_grad=True), to_torch(values, requires_grad=True)
    layer.eval()
    ref.eval()
    out, expected = layer(x), ref(tx)
    layer.train()
    layer(Tensor(_batch(spatial, step=2)))
    out.backward(upstream)
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, tx.grad)
    assert_close_torch(layer.W.grad.reshape(-1), ref.weight.grad)


@pytest.mark.gpu
@pytest.mark.parametrize("cls, spatial", _CASES)
def test_gpu_running_statistics(lunar, gpu, cls, spatial):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    layer, ref = _pair(cls, spatial)
    for step in range(5):
        values = _batch(spatial, step, size=step + 2)
        layer(Tensor(values))
        ref(to_torch(values))
    for name in _STATS:
        assert_close_torch(getattr(layer, name).reshape(-1), getattr(ref, name))
    layer.eval()
    ref.eval()
    _check_gradients(layer, ref, _batch(spatial, step=6))
