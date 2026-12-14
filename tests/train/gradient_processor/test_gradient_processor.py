"""Gradient processing after unscaling, independent of Trainer."""

import numpy as np
import pytest
import torch

from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.train.gradient_processor import GradientProcessor
from tests.helpers import assert_close_torch, to_torch

pytestmark = pytest.mark.usefixtures("lunar")


def _model(*gradients):
    model = Module()
    for i, grad in enumerate(gradients):
        array = backend.xp.array(grad, dtype=backend.DTYPE)
        param = Parameter(backend.xp.zeros_like(array))
        param.grad = array
        setattr(model, f"weight{i}", param)
    model.unused = Parameter([0.0])
    model.unused.grad = None
    return model


def _process_one(processor, model):
    # Inject one completed backward to isolate transforms from counter logic (K-280).
    processor.accum_step = 1
    return processor.process(model)


@pytest.mark.parametrize("k,count", [(1, 1), (2, 2), (3, 3), (3, 2)])
@pytest.mark.xfail(strict=True, reason="K-280")
def test_accumulation_matches_mean_loss(k, count):
    processor = GradientProcessor({"accumulation_steps": k})
    model = Module()
    model.w = Parameter([1.0, -0.5])
    ref = to_torch(model.w.master, requires_grad=True)
    for i in range(count):
        x = np.array([i + 1.0, 3.0 - i])
        (model.w.master * Tensor(x)).sum().backward()
        processor.accumulate()
        ((ref * to_torch(x)).sum() / count).backward()
        for _ in range(2):
            assert processor.step_ready() is (i + 1 == k)
            assert processor.accum_step == i + 1

    # Flush a partial group even if it is not ready yet.
    assert processor.process(model) is True
    assert_close_torch(model.w.grad, ref.grad)
    assert processor.accum_step == 0
    assert processor.step_ready() is False


@pytest.mark.xfail(strict=True, reason="K-280")
def test_reset_discards_partial_count():
    processor = GradientProcessor({"accumulation_steps": 2})
    processor.accumulate()
    processor.reset()
    assert processor.accum_step == 0
    assert processor.step_ready() is False


def _clip_reference(grads, options):
    params = []
    for grad in grads:
        p = torch.nn.Parameter(torch.zeros_like(grad))
        p.grad = grad.clone()
        if options.get("centralize") and grad.ndim > 1:
            # Yong et al. (2020): subtract each output unit's mean over its inputs.
            p.grad -= grad.flatten(1).mean(1).reshape(-1, *([1] * (grad.ndim - 1)))
        params.append(p)
    if "clip_norm" in options:
        torch.nn.utils.clip_grad_norm_(params, options["clip_norm"])
    if "clip_norm_per_layer" in options:
        for p in params:
            torch.nn.utils.clip_grad_norm_([p], options["clip_norm_per_layer"])
    if "clip_value" in options:
        torch.nn.utils.clip_grad_value_(params, options["clip_value"])
    return [p.grad for p in params]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"grad_noise_std": 0.0},
        {"centralize": True},
        {"clip_norm": 3},
        {"clip_norm": 100},
        {"clip_norm_per_layer": 4},
        {"clip_norm_per_layer": 100},
        {"clip_value": 2},
        {"clip_value": 100},
        {"centralize": True, "clip_norm": 8, "clip_norm_per_layer": 5, "clip_value": 3},
    ],
)
def test_gradient_transforms(options):
    model = _model([[3, -9, 2], [1, 4, 7]], [-2, 1], np.arange(16).reshape(2, 2, 2, 2))
    params = model.parameters()[:-1]
    expected = _clip_reference([to_torch(p.grad) for p in params], options)
    processor = GradientProcessor(options)
    assert _process_one(processor, model) is True
    for p, grad in zip(params, expected, strict=True):
        assert_close_torch(p.grad, grad)
    assert model.unused.grad is None
    assert processor.grad_norm_ema == pytest.approx(
        np.mean([g.norm().item() for g in expected])
    )


INVALID_ORDER = pytest.mark.xfail(strict=True, reason="K-289")


@pytest.mark.parametrize(
    "policy,bad",
    [
        ("skip", np.nan),
        pytest.param("skip", np.inf, marks=INVALID_ORDER),
        pytest.param("skip", -np.inf, marks=INVALID_ORDER),
        ("warn", np.nan),
        ("warn", np.inf),
        ("warn", -np.inf),
        pytest.param("zero", np.nan, marks=INVALID_ORDER),
        pytest.param("zero", np.inf, marks=INVALID_ORDER),
        pytest.param("zero", -np.inf, marks=INVALID_ORDER),
    ],
)
def test_invalid_before_clipping(policy, bad):
    model = _model([bad, 3], [4])
    processor = GradientProcessor({"nan_inf_policy": policy, "clip_norm": 1})
    with np.errstate(invalid="ignore"):
        accepted = _process_one(processor, model)
    assert accepted is (policy != "skip")
    if policy == "skip":
        np.testing.assert_array_equal(model.weight0.grad, [bad, 3])
        np.testing.assert_array_equal(model.weight1.grad, [4])
    elif policy == "zero":
        expected = _clip_reference(
            [to_torch([0.0, 3.0]), to_torch([4.0])], {"clip_norm": 1}
        )
        assert_close_torch(model.weight0.grad, expected[0])
        assert_close_torch(model.weight1.grad, expected[1])


@pytest.mark.xfail(strict=True, reason="K-289")
def test_zero_before_centralization():
    model = _model([[np.nan, 3, 6]])
    processor = GradientProcessor({"centralize": True, "nan_inf_policy": "zero"})
    assert _process_one(processor, model) is True
    np.testing.assert_array_equal(model.weight0.grad, [[-3, 0, 3]])


@pytest.mark.xfail(strict=True, reason="K-280")
def test_rejected_group_resets_counter():
    processor = GradientProcessor({"accumulation_steps": 2})
    processor.accumulate()
    processor.accumulate()
    assert processor.process(_model([np.inf])) is False
    assert processor.accum_step == 0
    assert processor.step_ready() is False


@pytest.mark.xfail(strict=True, reason="K-338")
def test_unknown_policy():
    model = _model([np.nan])
    with pytest.raises(ValueError):
        _process_one(GradientProcessor({"nan_inf_policy": "unknown"}), model)


@pytest.mark.parametrize(
    "option",
    [
        pytest.param(
            "grad_noise_std", marks=pytest.mark.xfail(strict=True, reason="K-258")
        ),
        pytest.param(
            "grad_noise_decay", marks=pytest.mark.xfail(strict=True, reason="K-258")
        ),
        pytest.param(
            "grad_ema_decay", marks=pytest.mark.xfail(strict=True, reason="K-258")
        ),
        pytest.param(
            "nan_inf_policy", marks=pytest.mark.xfail(strict=True, reason="K-258")
        ),
        pytest.param(
            "accumulation_steps", marks=pytest.mark.xfail(strict=True, reason="K-258")
        ),
        "centralize",
        "clip_norm",
        "clip_norm_per_layer",
        "clip_value",
    ],
)
def test_none_means_default(option):
    processor = GradientProcessor({option: None})
    model = _model([3, 4])
    assert _process_one(processor, model) is True
    np.testing.assert_array_equal(model.weight0.grad, [3, 4])
    assert processor.noise_decay == 0.999
    assert processor.ema_decay == 0.9
    assert _process_one(processor, _model([np.nan])) is False


@pytest.mark.xfail(strict=True, reason="K-280")
def test_noise_and_stats_count_accepted_steps():
    processor = GradientProcessor(
        dict(
            accumulation_steps=3,
            grad_noise_std=0.4,
            grad_noise_decay=0.5,
            grad_ema_decay=0.25,
            clip_value=1,
        )
    )
    ema = None
    variance = 0.0
    np.random.seed(42)
    rng = np.random.RandomState(42)
    for t, count in enumerate([3, 2, 3]):
        if t == 1:
            processor.accumulate()
            assert processor.process(_model([np.inf])) is False
        model = _model([2 * count, -0.75 * count])
        for _ in range(count):
            processor.accumulate()
        expected = [1.0, -0.75] + rng.normal(0, 0.4 * 0.5**t, size=2)
        assert processor.process(model) is True
        np.testing.assert_allclose(model.weight0.grad, expected)
        norm = np.linalg.norm(expected)
        if ema is None:
            ema = norm
        else:
            variance = 0.25 * variance + 0.75 * (norm - ema) ** 2
            ema = 0.25 * ema + 0.75 * norm
        assert processor.grad_norm_ema == pytest.approx(ema)
        assert processor.grad_norm_var == pytest.approx(variance)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_float32_gradient_device(device, request, lunar):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _model([3, 4])
    processor = GradientProcessor({"clip_norm": 2, "clip_value": 1.5})
    assert _process_one(processor, model) is True
    grad = model.weight0.grad
    assert backend.device_of(grad) == device
    assert grad.dtype == np.float32
    assert_close_torch(
        grad, _clip_reference([to_torch([3.0, 4.0])], processor.options)[0]
    )
