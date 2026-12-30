"""CUDA Adam updates against the original CuPy path and CPU PyTorch."""

import numpy as np
import pytest
import torch

from lunarlearn.core.backend import kernels
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import Adam, AdamW
from lunarlearn.nn.optim.schedulers import CosineAnnealing
from tests.helpers import assert_close_torch, to_torch

pytestmark = pytest.mark.gpu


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
