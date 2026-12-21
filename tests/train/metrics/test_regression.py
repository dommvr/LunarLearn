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
    *(pytest.param(name, multi, tensor, marks=pytest.mark.xfail(strict=True, reason="K-581"))
      for name in ("MSE", "MAE", "RMSE") for multi in (False, True) for tensor in (False, True)),
    *(pytest.param("R2Score", multi, False, marks=pytest.mark.xfail(strict=True, reason="K-611"))
      for multi in (False, True)),
    ("R2Score", False, True),
    pytest.param("R2Score", True, True, marks=pytest.mark.xfail(strict=True, reason="K-614")),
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
@pytest.mark.xfail(strict=True, reason="K-581")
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
    *(pytest.param(name, kind, marks=pytest.mark.xfail(strict=True, reason="K-581"))
      for name in ("MSE", "MAE", "RMSE") for kind in ("cupy", "gpu", "cpu")),
    pytest.param("R2Score", "cupy", marks=pytest.mark.xfail(strict=True, reason="K-611")),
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
