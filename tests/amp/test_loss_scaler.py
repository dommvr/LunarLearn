"""Loss scaling against analytical derivatives and the CPU PyTorch scaler."""

import gc
import weakref

import numpy as np
import pytest
import torch

from lunarlearn.amp import DynamicLossScaler, StaticLossScaler, amp
from lunarlearn.amp.loss_scaler import _read_scalars
from lunarlearn.core.backend.backend import to_device
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch
from tests.train.test_trainer import _HostReads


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
def test_static_rejects_nonfinite_gradients_without_changing_scale(lunar, ops_backend, bad):
    p, q = lunar.Parameter(1.0), lunar.Parameter([1.0, 2.0])
    p.master.grad = ops_backend.xp.array(12.0)
    q.master.grad = ops_backend.xp.array([1.0, bad])
    scaler = StaticLossScaler(4)
    assert scaler.unscale_grads(_Model(p, q)) is False
    assert scaler.scale == 4
    assert p.grad.item() == 12


def test_shared_parameter_is_unscaled_once(lunar):
    p = lunar.Parameter(1.0)
    p.master.grad = np.array(12.0)
    DynamicLossScaler(init_scale=4).unscale_grads(_Model(p, p))
    assert p.grad.item() == 3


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
        scaler.update()
        assert scaler.scale == expected
        if ready:
            assert p.grad.item() == factor


def test_dynamic_checkpoint_resumes_inside_growth_interval_and_respects_bounds(lunar):
    p = lunar.Parameter(1.0)
    model = _Model(p)
    source = DynamicLossScaler(init_scale=32, scale_factor=4, min_scale=4, max_scale=64, step=2)
    p.master.grad = np.array(np.inf)
    source.unscale_grads(model)
    source.update()
    p.master.grad = np.array(8.0)
    source.unscale_grads(model)
    source.update()
    checkpoint = source.state_dict()
    source.unscale_grads(model)  # Advancing the source must not mutate the snapshot.
    source.update()

    restored = DynamicLossScaler()
    restored.load_state_dict(checkpoint)
    assert (restored.scale, restored.good_steps) == (8, 1)
    for grad, expected in [(8, 32), (32, 32), (32, 64), (np.nan, 16), (np.inf, 4), (np.inf, 4)]:
        p.master.grad = np.array(float(grad))
        restored.unscale_grads(model)
        restored.update()
        assert restored.scale == expected


def test_load_state_dict_discards_pending_overflow(lunar):
    checkpoint = DynamicLossScaler(init_scale=32, step=3).state_dict()
    scaler = DynamicLossScaler(init_scale=16)
    p = lunar.Parameter(1.0)
    p.master.grad = np.array(np.inf)
    assert scaler.unscale_grads(_Model(p)) is False

    scaler.load_state_dict(checkpoint)
    scaler.update()

    assert scaler.state_dict() == checkpoint


def test_scaler_config_excludes_pending_overflow(lunar):
    scaler = DynamicLossScaler(init_scale=16)
    before = scaler.get_config()
    p = lunar.Parameter(1.0)
    p.master.grad = np.array(np.inf)
    assert scaler.unscale_grads(_Model(p)) is False

    after = scaler.get_config()
    assert after == before
    restored = DynamicLossScaler.from_config(after)
    restored.update()
    assert restored.scale == 16


@pytest.mark.parametrize("early", [False, True], ids=["automatic", "before-clipping"])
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
        amp.update_scale()
        if not np.isfinite(factor):
            assert len(optimizer.steps) == 1
    assert len(optimizer.steps) == 2
    assert optimizer.steps[0][0].item() == (2 if early else 3)
    assert optimizer.steps[1][0].item() == 1
    assert (state.scaler.scale, state.scaler.good_steps) == (4, 1)


@pytest.mark.gpu
def test_scaling_half_loss_after_autocast_uses_float32(lunar, gpu, monkeypatch):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(256)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    p = lunar.Parameter([512.0])
    with amp.autocast():
        loss = -p.to_compute()
    assert loss.dtype == np.float16
    scaled = amp.scale_loss(loss)
    assert scaled.dtype == np.float32
    assert scaled.data.item() == -512 * 256
    scaled.backward()
    assert p.grad.dtype == np.float32
    assert p.grad.item() == -256


@pytest.mark.gpu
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


@pytest.fixture
def active_scaler(lunar, monkeypatch):
    # Simulate the state after an AMP forward pass without requiring CUDA.
    lunar.set_dtype("float32")
    lunar.set_scaling_factor(16)
    state = amp._AmpState()
    state.active = True
    monkeypatch.setattr(amp, "STATE", state)
    return state.scaler


def test_update_counts_two_models_once_and_empty_update_preserves_progress(lunar, active_scaler):
    p, q = lunar.Parameter(1.0), lunar.Parameter(1.0)
    first, second = _Model(p), _Model(q)
    amp.scale_loss(p.master * 3).backward()
    amp.scale_loss(q.master * 5).backward()
    assert amp.unscale_grads(first) is True
    assert amp.unscale_grads(second) is True
    assert (active_scaler.scale, active_scaler.good_steps) == (16, 0)
    amp.update_scale()
    assert (active_scaler.scale, active_scaler.good_steps) == (16, 1)
    amp.update_scale()
    assert (active_scaler.scale, active_scaler.good_steps) == (16, 1)


def test_update_scale_ends_aborted_iteration(lunar, active_scaler):
    active_scaler.good_steps = 1
    p = lunar.Parameter(1.0)
    amp.scale_loss(p.master * 3).backward()
    assert p.grad.item() == 48

    amp.update_scale()

    assert (active_scaler.scale, active_scaler.good_steps) == (16, 1)
    with amp.autocast(enabled=False):
        loss = p.master * 5
    assert amp.scale_loss(loss) is loss


@pytest.mark.parametrize("factor,expected_steps", [
    pytest.param(3.0, 1, id="finite"),
    pytest.param(np.inf, 0, id="overflow"),
])
def test_update_scale_releases_model_after_step_attempt(lunar, active_scaler, factor, expected_steps):
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    model_ref = weakref.ref(model)
    amp.scale_loss(p.master * factor).backward()
    amp.step_if_ready(optimizer, model)
    assert len(optimizer.steps) == expected_steps

    del model
    gc.collect()
    assert model_ref() is not None

    amp.update_scale()
    gc.collect()
    assert model_ref() is None


def test_static_update_preserves_scale(lunar):
    scaler = StaticLossScaler(scale=16)
    p = lunar.Parameter(1.0)
    model = _Model(p)
    for grad in (48.0, np.inf, np.nan):
        p.master.grad = np.array(grad)
        scaler.unscale_grads(model)
        scaler.update()
        assert scaler.scale == 16


@pytest.mark.parametrize("first,order", [
    pytest.param(2.0, (0, 1), id="growth"),
    pytest.param(np.inf, (0, 1), id="overflow-first"),
    pytest.param(np.inf, (1, 0), id="overflow-last"),
])
def test_two_models_share_one_scale_until_update(lunar, active_scaler, first, order):
    active_scaler.step = 1
    reference = torch.amp.GradScaler("cpu", init_scale=16.0, growth_interval=1)
    params = [lunar.Parameter(1.0), lunar.Parameter(1.0)]
    models = [_Model(p) for p in params]
    optimizers = [_Optimizer(), _Optimizer()]
    weights = [torch.nn.Parameter(torch.tensor(1.0)) for _ in params]
    sgd = [torch.optim.SGD([w], lr=0.25) for w in weights]

    # Both backward passes use S, even if the first step would trigger backoff.
    for p, w, factor in zip(params, weights, (first, 3.0), strict=True):
        amp.scale_loss(p.master * factor).backward()
        reference.scale(w * factor).backward()

    scales = []
    for i in order:
        amp.step_if_ready(optimizers[i], models[i])
        reference.step(sgd[i])
        scales.append(active_scaler.scale)
    for p, w, optimizer in zip(params, weights, optimizers, strict=True):
        assert_close_torch(p.grad, w.grad)
        if w.item() == 1.0:
            assert optimizer.steps == []
        else:
            assert len(optimizer.steps) == 1
            assert_close_torch(optimizer.steps[0][0], w.grad)
    assert scales == [reference.get_scale()] * 2
    amp.update_scale()
    reference.update()
    assert active_scaler.scale == reference.get_scale()
    if not np.isfinite(first):
        assert active_scaler.good_steps == 0


@pytest.mark.parametrize("replace", [
    pytest.param(False, id="in-place"),
    pytest.param(True, id="replace-array"),
])
def test_clipped_gradient_survives_another_backward(lunar, active_scaler, replace):
    p, q = lunar.Parameter([1.0]), lunar.Parameter([1.0])
    model, optimizer = _Model(p), _Optimizer()
    other, other_optimizer = _Model(q), _Optimizer()
    amp.scale_loss(p.master * 3).backward()
    assert amp.unscale_grads(model) is True
    assert p.grad.item() == 3
    if replace:
        p.master.grad = np.clip(p.grad, -2, 2)
    else:
        np.clip(p.grad, -2, 2, out=p.grad)
    amp.scale_loss(q.master * 5).backward()
    amp.step_if_ready(optimizer, model)
    assert len(optimizer.steps) == 1
    assert optimizer.steps[0][0].item() == 2
    amp.step_if_ready(other_optimizer, other)
    assert other_optimizer.steps[0][0].item() == 5


@pytest.mark.parametrize("early", [False, True], ids=["step", "unscale"])
def test_disabled_autocast_after_backward_keeps_unscale(lunar, active_scaler, early):
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    amp.scale_loss(p.master * 3).backward()
    assert p.grad.item() == 48
    with amp.autocast(enabled=False):
        _ = -p.master
    if early:
        assert amp.unscale_grads(model) is True
        assert p.grad.item() == 3
    amp.step_if_ready(optimizer, model)
    assert optimizer.steps[0][0].item() == 3


def test_accumulated_losses_share_scale_after_disabled_autocast(lunar, active_scaler):
    p = lunar.Parameter(1.0)
    weight = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.25)
    reference = torch.amp.GradScaler("cpu", init_scale=16.0)

    amp.scale_loss(p.master * 3).backward()
    reference.scale(weight * 3).backward()
    with amp.autocast(enabled=False):
        loss = p.master * 5
    amp.scale_loss(loss).backward()
    reference.scale(weight * 5).backward()

    assert amp.unscale_grads(_Model(p)) is True
    reference.unscale_(optimizer)
    assert p.grad.item() == 8
    assert_close_torch(p.grad, weight.grad)


def test_unscaled_loss_allows_repeated_unscale_and_step(lunar, active_scaler):
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    with amp.autocast(enabled=False):
        loss = p.master * 3
    amp.scale_loss(loss).backward()
    for _ in range(2):
        assert amp.unscale_grads(model) is True
        amp.step_if_ready(optimizer, model)
    assert [step[0].item() for step in optimizer.steps] == [3, 3]
    assert (active_scaler.scale, active_scaler.good_steps) == (16, 0)


@pytest.mark.parametrize("dtype", [
    pytest.param(np.float16),
    np.float32,
])
def test_scale_loss_calls_activation_hook_once(lunar, active_scaler, dtype):
    loss = lunar.Tensor(2.0, dtype=dtype, requires_grad=True)
    seen = []

    def triple(out):
        seen.append(out.data.item())
        return out * 3

    loss.register_activation_hook(triple)
    scaled = amp.scale_loss(loss)
    scaled.backward()
    assert seen == [2 * 16]
    assert scaled.data.item() == 2 * 16 * 3
    assert loss.grad.item() == 16 * 3


def test_manual_steps_unscale_each_gradient_once(lunar, active_scaler):
    active_scaler.step = 2
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    for i, (factor, scale) in enumerate([(3, 16), (-2, 16), (5, 32)], start=1):
        p.zero_grad()
        amp.scale_loss(p.master * factor).backward()
        assert p.grad.item() == factor * scale
        if amp.unscale_grads(model):
            optimizer.step(model.parameters(with_layer=True))
        assert len(optimizer.steps) == i
        assert optimizer.steps[-1][0].item() == factor
        assert active_scaler.scale == scale
        amp.update_scale()


@pytest.mark.parametrize("action", ["unscale", "step"])
@pytest.mark.parametrize("new_backward", [False, True], ids=["repeat", "missing-update"])
def test_scaled_model_requires_update_before_reuse(lunar, active_scaler, action, new_backward):
    p = lunar.Parameter(1.0)
    model, optimizer = _Model(p), _Optimizer()
    amp.scale_loss(p.master * 3).backward()

    def run():
        if action == "unscale":
            amp.unscale_grads(model)
        else:
            amp.step_if_ready(optimizer, model)

    run()
    if new_backward:
        p.zero_grad()
        amp.scale_loss(p.master * 5).backward()
    with pytest.raises(RuntimeError):
        run()


@pytest.mark.gpu
@pytest.mark.parametrize("freeze_layer", [False, True])
def test_amp_frozen_nan_still_unscales_all(lunar, gpu, monkeypatch, freeze_layer):
    from lunarlearn.core.backend import backend
    from lunarlearn.nn import Module
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.optim.optimizers import SGD

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(16)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    model = Module()
    model.body = Dense(1)
    model.body.initialize((2,))
    model.body.frozen = freeze_layer
    model.body.W.frozen = not freeze_layer
    model.head = lunar.Parameter([1., 2.])
    ref = torch.tensor([1., 2.], requires_grad=True)
    (ref * 3).sum().backward()
    torch.optim.SGD([ref], lr=0.5).step()
    with amp.autocast():
        loss = (model.head.master * 3).sum() + model.body.W.master.sum()
    amp.scale_loss(loss).backward()
    model.body.W.grad[0, 0] = np.nan
    assert amp.unscale_grads(model)
    assert backend.xp.isnan(model.body.W.grad[0, 0])
    assert model.body.W.grad[0, 1].item() == 1
    amp.step_if_ready(SGD(learning_rate=0.5), model)
    amp.update_scale()
    assert_close_torch(model.head.data, ref)


@pytest.mark.xfail(strict=True, reason="K-996")
def test_frozen_dense_unscales_only_existing_gradients(lunar, ops_backend, monkeypatch):
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.optim.optimizers import SGD

    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(16)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if ops_backend.get_device() == "cpu":
        monkeypatch.setattr(amp._AmpState, "available", True)
    layer = Dense(1)
    layer.initialize((2,))
    layer.W.frozen = True
    layer.W.data.fill(0.5)
    layer.b.data.fill(0)
    with amp.autocast():
        loss = layer(lunar.Tensor([[1., 2.], [3., 4.]])).sum()
    assert layer.W.compute.dtype == np.float16
    amp.scale_loss(loss).backward()
    assert layer.b.grad.item() == 32
    assert amp.unscale_grads(layer)
    assert layer.b.grad.item() == 2
    amp.step_if_ready(SGD(learning_rate=0.25), layer)
    amp.update_scale()
    assert layer.b.data.item() == -0.5
    assert_close_torch(layer.W.data, [[0.5, 0.5]])
    assert layer.W.grad is None


# K-646: one check covers all gradients together, before any of them is unscaled.
@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_one_nonfinite_gradient_among_many_skips_the_step(lunar, ops_backend, bad, position):
    grads = [np.array(g, dtype=float) for g in ([[8.0, -4.0]], 12.0, [1.0, 2.0, 3.0], [[4.0]])]
    grads[position].reshape(-1)[-1] = bad
    params = [lunar.Parameter(np.zeros(g.shape)) for g in grads]
    for p, g in zip(params, grads, strict=True):
        p.master.grad = ops_backend.xp.array(g)
    scaler = DynamicLossScaler(init_scale=4)
    assert scaler.unscale_grads(_Model(*params)) is False
    # The whole group is rejected, so no gradient may be divided by the scale.
    for p, g in zip(params, grads, strict=True):
        np.testing.assert_array_equal(to_device(p.grad, "cpu"), g)
    scaler.update()
    assert (scaler.scale, scaler.good_steps) == (2, 0)


@pytest.mark.parametrize("scale", [4.0, 2.0**-24])
def test_finiteness_is_checked_before_unscaling(lunar, ops_backend, scale):
    # With S < 1, g / S overflows although the gradient of the scaled loss is finite.
    lunar.set_dtype("float32")
    value = np.float32(2.0**110)
    p = lunar.Parameter([0.0])
    p.master.grad = ops_backend.xp.full(1, value)
    with np.errstate(over="ignore"):
        assert StaticLossScaler(scale).unscale_grads(_Model(p)) is True
    assert p.grad.item() == (value / scale if scale == 4 else np.inf)


@pytest.mark.gpu
@pytest.mark.parametrize("bad", [None, "cpu", "gpu"])
def test_finiteness_across_devices(lunar, gpu, bad):
    p, q = lunar.Parameter([0.0, 0.0]), lunar.Parameter(lunar.Tensor([0.0]).to("gpu"))
    p.master.grad, q.master.grad = np.array([8.0, 4.0]), gpu.array([12.0])
    if bad is not None:
        (p if bad == "cpu" else q).master.grad[0] = np.nan
    assert StaticLossScaler(4).unscale_grads(_Model(p, q)) is (bad is None)
    if bad is None:
        assert_close_torch(p.grad, [2, 1])
        assert_close_torch(q.grad, [3])


def test_model_without_gradients_is_safe(lunar):
    assert StaticLossScaler(4).unscale_grads(_Model(lunar.Parameter(1.0))) is True


# =====================================================================
# Host reads of the scaler alone (review F4.10c-C)
# =====================================================================
@pytest.mark.parametrize("scaler", [StaticLossScaler, DynamicLossScaler])
def test_scaler_reads_the_host_once_for_all_parameters(lunar, monkeypatch, scaler):
    # The Trainer test sees the scaler only with AMP on a GPU. This one also runs on the CPU.
    counts = []
    for size in (2, 20):
        params = [lunar.Parameter([0.0, 0.0]) for _ in range(size)]
        for p in params:
            p.master.grad = np.array([8.0, 4.0]).view(_HostReads)
        monkeypatch.setattr(_HostReads, "count", 0)
        assert scaler(4).unscale_grads(_Model(*params)) is True
        counts.append(_HostReads.count)
    assert counts == [1, 1]


@pytest.mark.parametrize("devices", ["ccc", pytest.param("gcgc", marks=pytest.mark.gpu)])
def test_scalars_are_read_in_order(lunar, request, devices):
    values = [3.0, 1.0, 4.0, 2.0][:len(devices)]
    if "g" in devices:
        cupy = request.getfixturevalue("gpu")
    arrays = [cupy.array(v) if d == "g" else np.float64(v) for d, v in zip(devices, values, strict=True)]
    assert _read_scalars(arrays) == values
