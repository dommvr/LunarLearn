"""Regression metrics follow sklearn's uniform average across outputs."""

import numpy as np
import pytest
from sklearn import metrics as sk

ORACLES = {
    "MSE": sk.mean_squared_error,
    "MAE": sk.mean_absolute_error,
    "RMSE": sk.root_mean_squared_error,
    "R2Score": sk.r2_score,
}

# Different scales and error distributions distinguish pooling from averaging.
TARGET = np.array([[1., 10], [2, 20], [3, 25], [5, 40], [4, 30]])
PRED = TARGET + np.array([[0, 1], [1, -2], [-2, 4], [3, -8], [-1, 10]])


def _check(name, result, pred, target):
    expected = ORACLES[name](target, pred, multioutput="uniform_average")
    assert type(result) in (float, int)
    assert result == pytest.approx(expected, abs=1e-10)


# K-581 hides the pooled RMSE for multi-output data (K-614).
@pytest.mark.parametrize("name,multi,tensor", [
    *(pytest.param(name, multi, tensor)
      for name in ("MSE", "MAE", "RMSE") for multi in (False, True) for tensor in (False, True)),
    *(pytest.param("R2Score", multi, False)
      for multi in (False, True)),
    ("R2Score", False, True),
    pytest.param("R2Score", True, True),
])
def test_regression(lunar, name, multi, tensor):
    from lunarlearn.train import metrics

    pred, target = (PRED, TARGET) if multi else (PRED[:, 0], TARGET[:, 0])
    metric = getattr(metrics, name)()
    inputs = (lunar.Tensor(pred), lunar.Tensor(target)) if tensor else (pred, target)
    _check(name, metric.compute(*inputs), pred, target)
    _check(name, metric(*inputs), pred, target)


@pytest.mark.parametrize("name", ORACLES)
@pytest.mark.parametrize("multi", [False, True])
def test_regression_batches(lunar, name, multi):
    from lunarlearn.train import metrics

    pred, target = (PRED, TARGET) if multi else (PRED[:, 0], TARGET[:, 0])
    metric = getattr(metrics, name)()
    first = lunar.Tensor(pred[:2]), lunar.Tensor(target[:2])
    last = lunar.Tensor(pred[2:]), lunar.Tensor(target[2:])
    metric.update(*first)
    metric.compute(*last)
    _check(name, metric.value(), pred[:2], target[:2])
    metric(*last)
    _check(name, metric.value(), pred[:2], target[:2])
    metric.update(*last)
    _check(name, metric.value(), pred, target)
    metric.reset()
    metric.update(*last)
    _check(name, metric.value(), pred[2:], target[2:])


@pytest.mark.gpu
@pytest.mark.parametrize("name,kind", [
    *(pytest.param(name, kind)
      for name in ("MSE", "MAE", "RMSE") for kind in ("cupy", "gpu", "cpu")),
    pytest.param("R2Score", "cupy"),
    ("R2Score", "gpu"),
    ("R2Score", "cpu"),
])
def test_regression_device(lunar, gpu, name, kind):
    from lunarlearn.core.backend import backend
    from lunarlearn.train import metrics

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    pred, target = PRED[:, 0].astype("float32"), TARGET[:, 0].astype("float32")
    convert = gpu.asarray if kind == "cupy" else lambda x: lunar.Tensor(x, device=kind)
    metric = getattr(metrics, name)()
    _check(name, metric(convert(pred), convert(target)), pred, target)


# ---------------------------------------------------------------------------
# Review F4.5N-C (D-076)
# ---------------------------------------------------------------------------

def test_r2_constant_targets(lunar):
    # sklearn (force_finite) scores a constant target column 1.0 when it is
    # predicted exactly and 0.0 otherwise; batches keep the column constant.
    from lunarlearn.train.metrics import R2Score

    target = np.array([[2., 1], [2, 3], [2, 5], [2, 4]])
    pred = target + np.array([[0, 1], [0, -1], [0, 0], [0, 1]])
    metric = R2Score()
    for part in (slice(1), slice(1, 3), slice(3, None)):
        metric.update(lunar.Tensor(pred[part]), lunar.Tensor(target[part]))
    _check("R2Score", metric.value(), pred, target)
    _check("R2Score", R2Score()(pred[:, 0] + 1, target[:, 0]), pred[:, 0] + 1, target[:, 0])


@pytest.mark.parametrize("name", ORACLES)
def test_regression_unsigned(lunar, name):
    # Unsigned inputs are promoted before subtraction, so 1 - 3 is -2, not 254.
    from lunarlearn.train import metrics

    pred = np.array([[1, 200], [3, 0], [7, 9], [2, 2]], dtype=np.uint8)
    target = np.array([[3, 100], [1, 50], [4, 9], [0, 7]], dtype=np.uint8)
    expected = ORACLES[name](target.astype(float), pred.astype(float), multioutput="uniform_average")
    result = getattr(metrics, name)()(pred, target)
    assert type(result) in (float, int)
    assert result == pytest.approx(expected, abs=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ORACLES)
def test_regression_state_on_cpu(lunar, gpu, name):
    # The running state keeps only CPU arrays and Python numbers (D-125).
    from lunarlearn.core import Tensor
    from lunarlearn.core.backend import backend
    from lunarlearn.train import metrics

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    metric = getattr(metrics, name)()
    metric.update(Tensor(PRED.astype("float32"), device="gpu"), Tensor(TARGET.astype("float32"), device="gpu"))

    def leaves(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from leaves(item)
        else:
            yield value

    for value in leaves(list(vars(metric).values())):
        assert not isinstance(value, (Tensor, gpu.ndarray)), type(value)


@pytest.mark.parametrize("name", ORACLES)
def test_update_result_and_empty_value(lunar, name):
    # D-125: value() is 0.0 before the first update and after reset, and
    # update returns the result of its own batch, not the running value.
    from lunarlearn.train import metrics

    metric = getattr(metrics, name)()
    assert metric.value() == 0.0
    metric.update(PRED[:2], TARGET[:2])
    _check(name, metric.update(PRED[2:], TARGET[2:]), PRED[2:], TARGET[2:])
    metric.reset()
    assert metric.value() == 0.0


@pytest.mark.parametrize("name", ORACLES)
@pytest.mark.parametrize("target_dtype", [
    pytest.param(np.float16, marks=pytest.mark.xfail(strict=True, reason="K-619")), np.float32,
])
@pytest.mark.parametrize("stream", [False, True])
def test_half_regression(lunar, name, target_dtype, stream):
    from lunarlearn.train import metrics

    rng = np.random.default_rng(42)
    y = rng.normal(0, 300, 1000)
    pred = (y + rng.normal(0, 50, y.size)).astype(np.float16)
    target = y.astype(target_dtype)
    expected = ORACLES[name](target.astype(float), pred.astype(float))
    metric = getattr(metrics, name)()
    if stream:
        for i in range(0, y.size, 317):
            metric.update(pred[i:i + 317], target[i:i + 317])
        result = metric.value()
    else:
        result = metric(pred, target)
    assert np.isfinite(result)
    assert result == pytest.approx(expected, rel=1e-6)
