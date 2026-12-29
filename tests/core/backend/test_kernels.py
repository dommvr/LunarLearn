"""CUDA Adam updates against the original CuPy path and CPU PyTorch."""

import numpy as np
import pytest
import torch

from lunarlearn.core.backend import kernels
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
