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


@pytest.mark.parametrize(
    "policy,bad",
    [
        ("skip", np.nan),
        pytest.param("skip", np.inf),
        pytest.param("skip", -np.inf),
        ("warn", np.nan),
        ("warn", np.inf),
        ("warn", -np.inf),
        pytest.param("zero", np.nan),
        pytest.param("zero", np.inf),
        pytest.param("zero", -np.inf),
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


def test_zero_before_centralization():
    model = _model([[np.nan, 3, 6]])
    processor = GradientProcessor({"centralize": True, "nan_inf_policy": "zero"})
    assert _process_one(processor, model) is True
    np.testing.assert_array_equal(model.weight0.grad, [[-3, 0, 3]])


def test_rejected_group_resets_counter():
    processor = GradientProcessor({"accumulation_steps": 2})
    processor.accumulate()
    processor.accumulate()
    assert processor.process(_model([np.inf])) is False
    assert processor.accum_step == 0
    assert processor.step_ready() is False


def test_unknown_policy():
    model = _model([np.nan])
    with pytest.raises(ValueError):
        _process_one(GradientProcessor({"nan_inf_policy": "unknown"}), model)


@pytest.mark.parametrize(
    "option",
    [
        pytest.param(
            "grad_noise_std"
        ),
        pytest.param(
            "grad_noise_decay"
        ),
        pytest.param(
            "grad_ema_decay"
        ),
        pytest.param(
            "nan_inf_policy"
        ),
        pytest.param(
            "accumulation_steps"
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


def test_skip_preserves_accumulated_sums():
    processor = GradientProcessor({"accumulation_steps": 2})
    model = _model([6, -8], [np.inf, 10])
    before = [model.weight0.grad.copy(), model.weight1.grad.copy()]
    processor.accumulate()
    processor.accumulate()
    assert processor.process(model) is False
    np.testing.assert_array_equal(model.weight0.grad, before[0])
    np.testing.assert_array_equal(model.weight1.grad, before[1])


def test_grad_stats_frequency(capsys):
    processor = GradientProcessor({})
    for step in range(1, 101):
        assert _process_one(processor, _model([np.inf])) is False
        assert "[GradStats]" not in capsys.readouterr().out
        assert _process_one(processor, _model([3, 4])) is True
        assert capsys.readouterr().out.count("[GradStats]") == int(step in (50, 100))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("gpu", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize(
    "option,value,total,expected",
    [
        ("nan_inf_policy", "zero", np.inf, 0.0),
        ("clip_norm", 2, 8, 4 * 2 / (4 + 1e-6)),
        ("clip_norm_per_layer", 2, 8, 4 * 2 / (4 + 1e-6)),
        ("clip_value", 2, -8, -2.0),
    ],
)
def test_scalar_gradient(device, request, lunar, option, value, total, expected):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _model(total)
    processor = GradientProcessor({"accumulation_steps": 2, option: value})
    processor.accumulate()
    processor.accumulate()
    assert processor.process(model) is True
    grad = model.weight0.grad
    assert isinstance(grad, backend.xp.ndarray)
    assert grad.shape == ()
    assert grad.dtype == np.float32
    assert grad.item() == pytest.approx(expected)


@pytest.mark.parametrize(
    "option,value",
    [
        ("nan_inf_policy", "zero"),
        ("grad_noise_std", 0.4),
        ("grad_noise_decay", 0.5),
        ("grad_ema_decay", 0.25),
    ],
)
def test_live_options(option, value):
    options = {"grad_noise_std": 0.4} if option == "grad_noise_decay" else {}
    reference = GradientProcessor({**options, option: value})
    updated = GradientProcessor(options)
    options[option] = value
    first = np.inf if option == "nan_inf_policy" else 1.0
    for step, grad in enumerate([first, 5.0]):
        expected = _model([grad])
        actual = _model([grad])
        np.random.seed(42 + step)
        assert _process_one(reference, expected) is True
        np.random.seed(42 + step)
        assert _process_one(updated, actual) is True
        np.testing.assert_array_equal(actual.weight0.grad, expected.weight0.grad)
        assert updated.grad_norm_ema == reference.grad_norm_ema
        assert updated.grad_norm_var == reference.grad_norm_var


def test_invalid_live_policy_preserves_group():
    options = {}
    processor = GradientProcessor(options)
    model = _model([6, 8])
    processor.accumulate()
    processor.accumulate()
    options["nan_inf_policy"] = "unknown"
    with pytest.raises(ValueError, match="nan_inf_policy"):
        processor.process(model)
    assert processor.accum_step == 2
    assert processor.optimizer_steps == 0
    np.testing.assert_array_equal(model.weight0.grad, [6, 8])


def test_process_without_accumulate():
    with pytest.raises(RuntimeError, match="accumulate"):
        GradientProcessor({}).process(_model([1]))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_warn_preserves_norm_stats(bad):
    processor = GradientProcessor({"nan_inf_policy": "warn"})
    for step, grad in enumerate([[3, 4], [bad, 0], [3, 4]], start=1):
        assert _process_one(processor, _model(grad)) is True
        assert processor.optimizer_steps == step
        assert processor.grad_norm_ema == 5
        assert processor.grad_norm_var == 0


@pytest.mark.parametrize("policy", ["skip", "zero"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_frozen_nonfinite_does_not_affect_step(policy, bad):
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.optim.optimizers import SGD

    model = Module()
    model.body = Dense(1)
    model.body.initialize((2,))
    model.body.frozen = True
    model.body.W.grad = np.array([[bad, 2.]])
    model.head = Parameter([1., 2.])
    model.head.grad = np.array([3., 4.])
    frozen = to_torch(model.body.W.data, requires_grad=False)
    ref = to_torch(model.head.data, requires_grad=True)
    ref.grad = to_torch(model.head.grad)
    torch.optim.SGD([frozen, ref], lr=0.5).step()
    processor = GradientProcessor({"nan_inf_policy": policy})
    assert _process_one(processor, model)
    SGD(learning_rate=0.5).step(model.parameters(with_layer=True))
    assert_close_torch(model.head.data, ref)
    assert_close_torch(model.body.W.data, frozen)
    np.testing.assert_array_equal(model.body.W.grad, [[bad, 2.]])
    assert processor.grad_norm_ema == pytest.approx(5.0)


@pytest.mark.parametrize("option", [
    {"centralize": True}, {"clip_norm_per_layer": 0.1}, {"clip_value": 0.1}, {"grad_noise_std": 0.2},
])
def test_frozen_gradient_untouched_until_zero_grad(option):
    grad = np.array([[1., 3.], [2., 4.]])
    model = _model(grad, grad)
    model.weight0.frozen = True
    processor = GradientProcessor(option)
    assert _process_one(processor, model)
    np.testing.assert_array_equal(model.weight0.grad, grad)
    assert not np.array_equal(model.weight1.grad, grad)
    assert processor.grad_norm_ema == pytest.approx(np.linalg.norm(model.weight1.grad))
    model.zero_grad()
    assert model.weight0.grad is None


# K-646: checks that cover all gradients together must still see each of them.
_SHAPES = [(2, 3), (), (4,), (1, 2, 2)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("position", range(len(_SHAPES)))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("policy", ["zero", "skip", "warn"])
def test_one_nonfinite_gradient_among_many(device, request, lunar, capsys, policy, bad, position):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    rng = np.random.default_rng(42)
    grads = [np.array(rng.normal(size=shape)) for shape in _SHAPES]
    grads[position].reshape(-1)[-1] = bad
    model = _model(*grads)
    processor = GradientProcessor({"nan_inf_policy": policy})
    assert _process_one(processor, model) is (policy != "skip")

    message = {"zero": "zeroed", "skip": "skipping optimizer step", "warn": "Warning"}[policy]
    assert message in capsys.readouterr().out
    if policy == "zero":
        grads = [np.where(np.isfinite(g), g, 0.0) for g in grads]
        assert processor.grad_norm_ema == pytest.approx(np.mean([to_torch(g).norm().item() for g in grads]))
    else:
        assert processor.grad_norm_ema is None
    for param, grad in zip(model.parameters(), grads, strict=False):
        np.testing.assert_array_equal(backend.to_device(param.grad, "cpu"), grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype,master,value", [
    ("float16", "float32", 300.0),   # 300**2 = 9e4 > 65504
    ("float32", "float64", 1e25),    # 1e50 > 3.4e38
])
def test_norms_use_master_precision(device, request, lunar, dtype, master, value):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(master)
    model = _model([3.0, 4.0], [1.0])
    grads = [np.array([value, -value], dtype=dtype), np.array([1.0], dtype=dtype)]
    for param, grad in zip(model.parameters(), grads, strict=False):
        param.grad = backend.xp.array(grad)  # clipping works in place
    norms = [to_torch(g.astype("float64")).norm().item() for g in grads]

    # The statistic is the mean of the parameter norms, not the joint norm.
    statistics = GradientProcessor({})
    assert _process_one(statistics, model) is True
    assert statistics.grad_norm_ema == pytest.approx(np.mean(norms), rel=1e-6)

    clipped = GradientProcessor({"clip_norm": 2.0})
    assert _process_one(clipped, model) is True
    scale = 2.0 / np.linalg.norm(norms)
    assert_close_torch(model.weight0.grad.astype("float64"), grads[0].astype("float64") * scale,
                       rtol=2e-3, atol=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_per_parameter_clipping_with_warn(bad):
    # A NaN norm gives no scale, so its gradient stays. An infinite norm gives the scale 0.
    model = _model([bad, 3.0], [3.0, 4.0], [0.3, 0.4])
    processor = GradientProcessor({"nan_inf_policy": "warn", "clip_norm_per_layer": 1})
    with np.errstate(invalid="ignore"):
        assert _process_one(processor, model) is True
    expected = [bad, 3.0] if np.isnan(bad) else [np.nan, 0.0]
    np.testing.assert_array_equal(model.weight0.grad, expected)
    np.testing.assert_allclose(model.weight1.grad, [0.6, 0.8], rtol=1e-6)
    np.testing.assert_array_equal(model.weight2.grad, [0.3, 0.4])


@pytest.mark.gpu
@pytest.mark.parametrize("bad", [None, "cpu", "gpu"])
def test_parameters_on_both_devices(lunar, gpu, bad):
    # The backend stays on the CPU, and one parameter lives on the GPU.
    model = _model([3.0, 4.0], [0.0], [6.0, 8.0])
    model.weight1 = Parameter(lunar.Tensor(np.zeros(2)).to("gpu"))
    model.weight1.grad = gpu.array([5.0, 12.0])
    if bad is not None:
        (model.weight0 if bad == "cpu" else model.weight1).grad[0] = np.nan
    processor = GradientProcessor({})
    assert _process_one(processor, model) is (bad is None)
    assert processor.grad_norm_ema == (None if bad else (5 + 13 + 10) / 3)
    assert isinstance(model.weight0.grad, np.ndarray)
    assert isinstance(model.weight1.grad, gpu.ndarray)


def _mixed_model(lunar, gpu, device, seed=0):
    """Model with one layer on the CPU, one on the GPU and the given active backend."""
    rng = np.random.default_rng(seed)
    grads = [rng.normal(size=(3, 4)), rng.normal(size=(2, 3))]
    model = Module()
    for name, grad in zip(("host", "card"), grads, strict=True):
        layer = Module()
        layer.W = Parameter(np.zeros_like(grad))
        layer.W.grad = grad.copy()
        setattr(model, name, layer)
    model.card.W = Parameter(lunar.Tensor(np.zeros_like(grads[1])).to("gpu"))
    model.card.W.grad = gpu.asarray(grads[1])
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    return model, grads


def _check_mixed_devices(model, gpu):
    assert isinstance(model.host.W.grad, np.ndarray)
    assert isinstance(model.card.W.grad, gpu.ndarray)
    assert model.host.W.grad.dtype == model.card.W.grad.dtype == np.float64


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("options", [
    {}, {"clip_norm": 0.5}, {"clip_norm_per_layer": 0.5}, {"clip_value": 0.3}, {"centralize": True},
], ids=["average", "clip_norm", "clip_norm_per_layer", "clip_value", "centralize"])
@pytest.mark.xfail(strict=True, reason="K-647")
def test_accumulation_on_both_devices(lunar, gpu, device, options):
    model, sums = _mixed_model(lunar, gpu, device)
    processor = GradientProcessor({"accumulation_steps": 2, **options})
    processor.accumulate()
    processor.accumulate()
    assert processor.process(model) is True
    _check_mixed_devices(model, gpu)
    expected = _clip_reference([to_torch(total / 2) for total in sums], options)
    for layer, grad in zip((model.host, model.card), expected, strict=True):
        assert_close_torch(layer.W.grad, grad)
    norms = [torch.linalg.vector_norm(grad).item() for grad in expected]
    assert processor.grad_norm_ema == pytest.approx(sum(norms) / 2)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.xfail(strict=True, reason="K-647")
def test_noise_on_both_devices(lunar, gpu, device):
    model, grads = _mixed_model(lunar, gpu, device)
    assert _process_one(GradientProcessor({"grad_noise_std": 0.1}), model) is True
    _check_mixed_devices(model, gpu)
    for layer, before in zip((model.host, model.card), grads, strict=True):
        noise = backend.to_device(layer.W.grad, "cpu") - before
        assert np.all(noise != 0)
        # Ten standard deviations: the noise replaces neither the gradient nor its scale.
        assert np.abs(noise).max() < 1


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.xfail(strict=True, reason="K-647"))])
def test_zero_policy_on_both_devices(lunar, gpu, device):
    model, grads = _mixed_model(lunar, gpu, device)
    for layer, grad in zip((model.host, model.card), grads, strict=True):
        layer.W.grad[0, 1] = np.nan
        grad[0, 1] = 0
    assert _process_one(GradientProcessor({"nan_inf_policy": "zero"}), model) is True
    _check_mixed_devices(model, gpu)
    for layer, grad in zip((model.host, model.card), grads, strict=True):
        np.testing.assert_array_equal(backend.to_device(layer.W.grad, "cpu"), grad)


def test_model_without_gradients_is_accepted():
    model = _model([1.0])
    model.weight0.grad = None
    processor = GradientProcessor({"clip_norm": 1.0, "clip_norm_per_layer": 1.0})
    assert _process_one(processor, model) is True
    assert processor.grad_norm_ema is None


# =====================================================================
# Joint norm at the limits of float32 (review F4.10c-C)
# =====================================================================
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_joint_norm_adds_parameters_in_double_precision(device, request, lunar):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # Each square 2.56e38 fits in float32, but their sum 5.1e38 exceeds the maximum 3.4e38.
    grads = [np.array([1.6e19], dtype="float32"), np.array([-1.6e19], dtype="float32")]
    model = _model(*grads)
    assert _process_one(GradientProcessor({"clip_norm": 2.0}), model) is True
    expected = _clip_reference([to_torch(g.astype("float64")) for g in grads], {"clip_norm": 2.0})
    for param, grad in zip(model.parameters(), expected, strict=False):
        assert_close_torch(param.grad.astype("float64"), grad, rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("option", [None, "clip_norm", "clip_norm_per_layer"])
def test_infinite_norm_of_finite_gradients_is_not_a_nonfinite_gradient(device, request, lunar, capsys, option):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # 1e25 is finite, but 1e50 is not: the norm is infinite and the clipping scale 1 / inf is 0.
    large = np.array([1e25, -1e25], dtype="float32")
    model = _model(large, [3.0, 4.0])
    processor = GradientProcessor({"nan_inf_policy": "skip", option: 1.0} if option else {})
    with np.errstate(over="ignore"):
        assert _process_one(processor, model) is True
    assert "NaN/Inf" not in capsys.readouterr().out
    assert processor.optimizer_steps == 1
    expected = {None: (large, [3.0, 4.0]), "clip_norm": ([0, 0], [0, 0]),
                "clip_norm_per_layer": ([0, 0], [0.6, 0.8])}[option]
    for param, grad in zip(model.parameters(), expected, strict=False):
        np.testing.assert_allclose(backend.to_device(param.grad, "cpu"), grad, rtol=1e-6)


def test_nan_joint_norm_leaves_all_gradients_with_warn():
    model = _model([np.nan, 3.0], [30.0, 40.0])
    assert _process_one(GradientProcessor({"nan_inf_policy": "warn", "clip_norm": 1.0}), model) is True
    np.testing.assert_array_equal(model.weight0.grad, [np.nan, 3.0])
    np.testing.assert_array_equal(model.weight1.grad, [30.0, 40.0])
