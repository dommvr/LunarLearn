"""Loss scaling against analytical derivatives and the CPU PyTorch scaler."""

import numpy as np
import pytest
import torch

from lunarlearn.amp import DynamicLossScaler, StaticLossScaler, amp
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch


class _Model:
    def __init__(self, *params):
        self.params = params

    def parameters(self, with_layer=False):
        if with_layer:
            return [{"param": p, "layer": self} for p in self.params]
        return list(self.params)


class _Optimizer:
    def __init__(self):
        self.steps = []

    def step(self, params):
        self.steps.append([entry["param"].grad.copy() for entry in params])


@pytest.mark.xfail(strict=True, reason="K-238")
def test_static_scale_loss_and_master_gradients(lunar, ops_backend):
    p = lunar.Parameter([2.0, -0.5])
    b = lunar.Parameter(0.25)
    unused = lunar.Parameter(1.0)
    scaler = StaticLossScaler(scale=8)
    scaled = scaler.scale_loss((p.master * p.master + b.master).sum())
    assert scaled.data.item() == 8 * (4 + 0.25 + 2 * 0.25)
    scaled.backward()
    # d(sum(p**2 + b))/dp = 2p and db receives one contribution per element.
    assert_close_torch(p.grad, [32, -8])
    assert b.grad.item() == 16
    ready = scaler.unscale_grads(_Model(p, b, unused))
    assert_close_torch(p.grad, [4, -1])
    assert b.grad.item() == 2
    assert unused.grad is None
    assert ready is True
    assert scaler.scale == 8


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.xfail(strict=True, reason="K-238")
def test_static_rejects_nonfinite_gradients_without_changing_scale(lunar, ops_backend, bad):
    p, q = lunar.Parameter(1.0), lunar.Parameter([1.0, 2.0])
    p.master.grad = ops_backend.xp.array(12.0)
    q.master.grad = ops_backend.xp.array([1.0, bad])
    scaler = StaticLossScaler(4)
    assert scaler.unscale_grads(_Model(p, q)) is False
    assert scaler.scale == 4
    assert p.grad.item() == 12


@pytest.mark.xfail(strict=True, reason="K-240")
def test_shared_parameter_is_unscaled_once(lunar):
    p = lunar.Parameter(1.0)
    p.master.grad = np.array(12.0)
    DynamicLossScaler(init_scale=4).unscale_grads(_Model(p, p))
    assert p.grad.item() == 3


@pytest.mark.xfail(strict=True, reason="K-239")
def test_finiteness_is_elementwise_even_if_sum_overflows(lunar, ops_backend):
    lunar.set_dtype("float32")
    p = lunar.Parameter([0.0, 0.0])
    p.master.grad = ops_backend.xp.full(2, np.finfo(np.float32).max, dtype=np.float32)
    with np.errstate(over="ignore"):
        assert StaticLossScaler().check_if_safe(_Model(p)) is True


def _reference_scales(factors):
    # The chosen sequence never reaches LunarLearn's min/max bounds.
    scaler_cls = getattr(getattr(torch, "amp", None), "GradScaler", None)
    scaler = None
    if scaler_cls is not None:
        scaler = scaler_cls("cpu", init_scale=16.0, growth_factor=2.0,
                            backoff_factor=0.5, growth_interval=2)
    if scaler is None or not scaler.is_enabled():
        scale, good = 16.0, 0
        for factor in factors:
            if not np.isfinite(factor):
                scale, good = scale / 2, 0
            else:
                good += 1
                if good == 2:
                    scale, good = scale * 2, 0
            yield scale
        return

    p = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([p], lr=0.01)
    for factor in factors:
        optimizer.zero_grad()
        scaler.scale(p * factor).backward()
        scaler.step(optimizer)
        scaler.update()
        yield scaler.get_scale()


@pytest.mark.parametrize("ops_backend", [
    "cpu", pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="K-239")]),
], indirect=True)
def test_dynamic_scale_sequence_and_unscale_with_previous_scale(lunar, ops_backend):
    lunar.set_dtype("float32")
    scaler = DynamicLossScaler(init_scale=16, scale_factor=2, step=2)
    p = lunar.Parameter(1.0)
    model = _Model(p)
    factors = [3.0, np.inf, -1.0, 2.0, 3.0, np.nan, 2.0, 1.0, 3.0, 4.0]
    for factor, expected in zip(factors, _reference_scales(factors), strict=True):
        p.zero_grad()
        scaler.scale_loss(p.master * factor).backward()
        ready = scaler.unscale_grads(model)
        assert ready is bool(np.isfinite(factor))
        assert scaler.scale == expected
        if ready:
            assert p.grad.item() == factor


@pytest.mark.xfail(strict=True, reason="K-241")
def test_dynamic_checkpoint_resumes_inside_growth_interval_and_respects_bounds(lunar):
    p = lunar.Parameter(1.0)
    model = _Model(p)
    source = DynamicLossScaler(init_scale=32, scale_factor=4, min_scale=4, max_scale=64, step=2)
    p.master.grad = np.array(np.inf)
    source.unscale_grads(model)
    p.master.grad = np.array(8.0)
    source.unscale_grads(model)
    checkpoint = source.state_dict()
    source.unscale_grads(model)  # Advancing the source must not mutate the snapshot.

    restored = DynamicLossScaler()
    restored.load_state_dict(checkpoint)
    assert (restored.scale, restored.good_steps) == (8, 1)
    for grad, expected in [(8, 32), (32, 32), (32, 64), (np.nan, 16), (np.inf, 4), (np.inf, 4)]:
        p.master.grad = np.array(float(grad))
        restored.unscale_grads(model)
        assert restored.scale == expected


@pytest.mark.parametrize("early", [
    False, pytest.param(True, marks=pytest.mark.xfail(strict=True, reason="K-242")),
], ids=["automatic", "before-clipping"])
def test_step_skips_invalid_updates_and_unscales_once(lunar, monkeypatch, early):
    # Exercise the post-forward training helpers independently of GPU availability.
    state = amp._AmpState()
    state.active = True
    monkeypatch.setattr(amp, "STATE", state)
    lunar.set_scaling_factor(16)
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    for factor in (3.0, np.inf, np.nan, 1.0):
        p.zero_grad()
        amp.scale_loss(p.master * factor).backward()
        if early and amp.unscale_grads(model):
            np.clip(p.grad, -2, 2, out=p.grad)
        amp.step_if_ready(optimizer, model)
        if not np.isfinite(factor):
            assert len(optimizer.steps) == 1
    assert len(optimizer.steps) == 2
    assert optimizer.steps[0][0].item() == (2 if early else 3)
    assert optimizer.steps[1][0].item() == 1
    assert (state.scaler.scale, state.scaler.good_steps) == (4, 1)


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-243")
def test_scaling_half_loss_after_autocast_uses_float32(lunar, gpu, monkeypatch):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(256)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    p = lunar.Parameter([512.0])
    with amp.autocast():
        loss = p.to_compute().sum()
    assert loss.dtype == np.float16
    scaled = amp.scale_loss(loss)
    assert scaled.dtype == np.float32
    assert scaled.data.item() == 512 * 256
    scaled.backward()
    assert p.grad.dtype == np.float32
    assert p.grad.item() == 256


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-243")
def test_scaling_float32_loss_inside_autocast_avoids_half_overflow(lunar, gpu, monkeypatch):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(2**16)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    p = lunar.Parameter(2.0)
    with amp.autocast():
        scaled = amp.scale_loss(p.master)
    assert scaled.dtype == np.float32
    assert scaled.data.item() == 2 * 2**16
    scaled.backward()
    assert p.grad.item() == 2**16
    assert amp.unscale_grads(_Model(p)) is True
    assert p.grad.item() == 1
