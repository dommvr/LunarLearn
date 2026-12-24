"""Mixins from ml/base.py on small classes, and the D-139 contract of every registered estimator."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, r2_score

from tests.helpers import _as_numpy
from tests.ml.contract_checks import (
    CPU_CHECKS,
    GPU_CHECKS,
    REGISTRY,
    assert_rejects,
    contract_params,
)

_X = np.arange(12.0).reshape(6, 2)


# ======================================================
# Contract
# ======================================================
@pytest.mark.parametrize(("contract", "check"), contract_params(REGISTRY, CPU_CHECKS))
def test_contract(lunar, contract, check):
    check(contract, lunar)


@pytest.mark.gpu
@pytest.mark.parametrize(("contract", "check"), contract_params(REGISTRY, GPU_CHECKS))
def test_contract_gpu(lunar, gpu, contract, check):
    check(contract, lunar)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["PolynomialFeatures", "Normalizer", "Binarizer"])
def test_models_without_arrays_work_on_both_devices(lunar, gpu, name):
    # Their state is Python numbers, so fit on one device is enough for the other one.
    from sklearn import preprocessing as sk

    from lunarlearn.ml import preprocessing

    lunar.set_dtype("float32")
    X = _X - 4.5  # both signs for Binarizer
    expected = getattr(sk, name)().fit_transform(X)
    for fitted_on, used_on in (("cpu", "gpu"), ("gpu", "cpu")):
        for device in (fitted_on, used_on):
            if device == "gpu":
                lunar.use_gpu(warmup=False)
            else:
                lunar.use_cpu()
            if device == fitted_on:
                model = getattr(preprocessing, name)().fit(X.tolist())
        result = model.transform(X.tolist())
        assert result.device == used_on
        np.testing.assert_allclose(_as_numpy(result), expected, rtol=1e-6)


def test_registry_names_are_unique():
    names = [contract.name for contract in REGISTRY]
    assert len(set(names)) == len(names)


# ======================================================
# Mixins
# ======================================================
def _fixed(mixin, predictions):
    """Build an estimator with fixed predictions, so that only the mixin is under test."""
    from lunarlearn.core import Tensor
    from lunarlearn.ml.base import Estimator

    class Fixed(Estimator, mixin):
        def fit(self, X, *, offset=0):
            self.offset = offset
            return self

        def predict(self, X):
            values = np.asarray(predictions)
            return Tensor(values, dtype=values.dtype)

        def transform(self, X):
            return X + self.offset

    return Fixed()


def _tensor(values):
    from lunarlearn.core import Tensor

    values = np.asarray(values)
    return Tensor(values, dtype=values.dtype)


_CONTAINERS = {"tensor": _tensor, "numpy": np.array, "list": np.ndarray.tolist}


def _check_score(model, y, expected):
    score = model.score(_X, y)
    assert type(score) is float
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_estimator_needs_fit():
    from lunarlearn.ml.base import Estimator

    class WithoutFit(Estimator):
        pass

    class OnlyFit(Estimator):
        def fit(self, X, y=None):
            return self

    with pytest.raises(TypeError, match="fit"):
        WithoutFit()
    with pytest.raises(NotImplementedError):
        OnlyFit().fit(None).predict(None)


# Class 2 is never predicted and class 0 is predicted for a wrong sample, so micro, macro and
# weighted averages differ.
_TRUE, _PREDICTED = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 0, 1, 0, 1])


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
@pytest.mark.parametrize("labels", [(0, 1, 2), (2, 5, 9), (-1, 1, 1), (0, 1, 1)], ids=str)
def test_classifier_score_is_accuracy(lunar, labels, dtype, container):
    from lunarlearn.ml.base import ClassifierMixin

    y, predictions = np.array(labels)[_TRUE], np.array(labels)[_PREDICTED]
    model = _fixed(ClassifierMixin, predictions.astype(np.int32 if dtype == np.int32 else np.int64))
    expected = accuracy_score(y, predictions)
    y = y.astype(dtype)

    _check_score(model, _CONTAINERS[container](y), expected)
    _check_score(model, _CONTAINERS[container](y[:, None]), expected)


_TARGETS = np.array([1.0, -2.0, 0.5, 4.0, 3.0, -1.5])


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize(
    ("y", "predictions"),
    [
        (_TARGETS, _TARGETS + np.array([0.1, -0.3, 0.2, 0.0, -0.5, 0.4])),
        (_TARGETS, np.full(6, 0.5)),
        (_TARGETS, -3 * _TARGETS),
        (np.full(6, 2.0), np.full(6, 2.0)),
        (np.full(6, 2.0), np.full(6, 2.5)),
    ],
    ids=["close", "constant", "negative", "exact-constant-y", "constant-y"],
)
def test_regressor_score_is_r2(lunar, y, predictions, container):
    from lunarlearn.ml.base import RegressorMixin

    model = _fixed(RegressorMixin, predictions)
    expected = r2_score(y, predictions)

    _check_score(model, _CONTAINERS[container](y), expected)
    _check_score(model, _CONTAINERS[container](y[:, None]), expected)


def _wrong_targets():
    cases = {
        "two-columns": np.tile(_TRUE[:, None], 2),
        "row": _TRUE[None],
        "3d": _TRUE[:, None, None],
        "short": _TRUE[:-1],
        "long": np.append(_TRUE, 1),
        "empty": _TRUE[:0],
        "nan": np.where(_TRUE == 2, np.nan, _TRUE),
        "inf": np.where(_TRUE == 2, np.inf, _TRUE),
    }
    for mixin in ("ClassifierMixin", "RegressorMixin"):
        for name, y in cases.items():
            yield pytest.param(mixin, y, id=f"{mixin}-{name}")


@pytest.mark.parametrize(("mixin", "y"), _wrong_targets())
def test_score_rejects_wrong_targets(lunar, mixin, y):
    from lunarlearn.ml import base

    model = _fixed(getattr(base, mixin), _PREDICTED)
    assert_rejects(model.score, _tensor(_X), _tensor(y))


@pytest.mark.parametrize("y", [None, _TRUE, [1, 2]], ids=["none", "labels", "short"])
def test_fit_predict_ignores_y(lunar, y):
    from lunarlearn.ml.base import ClusterMixin

    model = _fixed(ClusterMixin, _TRUE)
    result = model.fit_predict(_tensor(_X), y, offset=3)
    np.testing.assert_array_equal(_as_numpy(result), _TRUE)
    assert model.offset == 3


def test_fit_transform_passes_arguments(lunar):
    from lunarlearn.ml.base import TransformMixin

    result = _fixed(TransformMixin, _TRUE).fit_transform(_tensor(_X), offset=3)
    np.testing.assert_array_equal(_as_numpy(result), _X + 3)


@pytest.mark.parametrize("args", [(_TRUE,), ([1, 2],)], ids=["array", "list"])
@pytest.mark.parametrize(
    "keyword", [pytest.param(False, marks=pytest.mark.xfail(strict=True, reason="K-706")), True]
)
def test_fit_transform_passes_targets(lunar, args, keyword):
    # LDA needs y. scikit-learn has fit_transform(X, y=None) in every class.
    from lunarlearn.ml.base import Estimator, TransformMixin

    class Supervised(Estimator, TransformMixin):
        def fit(self, X, y=None, *, offset=0):
            self.y, self.offset = y, offset
            return self

        def transform(self, X):
            return X + self.offset

    y = args[0]
    model = Supervised()
    result = model.fit_transform(_X, y=y, offset=2) if keyword else model.fit_transform(_X, y, offset=2)
    assert model.y is y
    np.testing.assert_array_equal(_as_numpy(result), _X + 2)
    np.testing.assert_array_equal(_as_numpy(model.fit_transform(_X)), _X)
    assert model.y is None


@pytest.mark.xfail(strict=True, reason="K-706")
def test_fit_transform_without_targets(lunar):
    # y=None is not passed on, so it also works for a class whose fit has no y.
    from lunarlearn.ml.base import TransformMixin

    model = _fixed(TransformMixin, _TRUE)
    np.testing.assert_array_equal(_as_numpy(model.fit_transform(_X, None)), _X)


def test_fit_transform_rejects_unused_targets(lunar):
    from lunarlearn.ml.base import TransformMixin

    with pytest.raises(TypeError):
        _fixed(TransformMixin, _TRUE).fit_transform(_X, _TRUE)


@pytest.mark.parametrize(
    "container",
    [
        "tensor",
        pytest.param("numpy", marks=pytest.mark.xfail(strict=True, reason="K-705")),
        pytest.param("list", marks=pytest.mark.xfail(strict=True, reason="K-705")),
    ],
)
@pytest.mark.parametrize("mixin", ["ClassifierMixin", "RegressorMixin", "ClusterMixin"])
def test_mixins_do_not_round_X(lunar, mixin, container):
    # Recommenders have identifiers in X. In float32, 2**24 + 1 would become 2**24, another user.
    from lunarlearn.core import Tensor
    from lunarlearn.ml import base

    lunar.set_dtype("float32")
    seen = []

    class Recorder(base.Estimator, getattr(base, mixin)):
        def fit(self, X):
            seen.append(X)
            return self

        def predict(self, X):
            seen.append(X)
            return Tensor(np.zeros(len(X.data)), dtype=np.int64)

    identifiers = np.array([[2**24 + 1, 0], [2**24, 1], [3, 2**24 + 3]])
    X = _CONTAINERS[container](identifiers)
    if mixin == "ClusterMixin":
        Recorder().fit_predict(X)
        assert len(seen) == 2
    else:
        Recorder().score(X, np.array([0, 1, 2]))
        assert len(seen) == 1
    for values in seen:
        np.testing.assert_array_equal(_as_numpy(values), identifiers)


@pytest.mark.gpu
@pytest.mark.parametrize("mixin", ["ClassifierMixin", "RegressorMixin"])
@pytest.mark.parametrize("container", [*_CONTAINERS, "cupy"])
def test_score_gpu(lunar, gpu, mixin, container):
    from lunarlearn.ml import base

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    metric = accuracy_score if mixin == "ClassifierMixin" else r2_score
    make = gpu.asarray if container == "cupy" else _CONTAINERS[container]
    model = _fixed(getattr(base, mixin), _PREDICTED)
    score = model.score(make(_X), make(_TRUE))
    assert type(score) is float
    assert score == pytest.approx(metric(_TRUE, _PREDICTED), rel=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("mixin", ["ClassifierMixin", "RegressorMixin"])
def test_score_rejects_targets_on_another_device(lunar, gpu, mixin):
    from lunarlearn.core import Tensor
    from lunarlearn.ml import base

    model = _fixed(getattr(base, mixin), _PREDICTED)
    for y in (Tensor(_TRUE, dtype=np.int64, device="gpu"), gpu.asarray(_TRUE)):
        with pytest.raises(RuntimeError, match=r"\.to\(|use_[cg]pu"):
            model.score(_tensor(_X), y)
