"""Shared input functions of ml/base.py, tested on small estimators built only from them.

Preprocessing does not use _check_X_y or the labels of a classifier, so the registry alone
would leave them untested until the first supervised family.
"""

import numpy as np
import pytest

from lunarlearn.ml.base import ClassifierMixin, ClusterMixin, Estimator, RegressorMixin
from tests.ml import contract_checks as checks
from tests.ml.contract_checks import CPU_CHECKS, GPU_CHECKS, Contract, contract_params


# ======================================================
# Small estimators
# ======================================================
class _Regressor(Estimator, RegressorMixin):
    """y = mean(y) + (x - mean(x)) @ w with a simple, not optimal w."""

    mean_ = None

    def fit(self, X, y):
        from lunarlearn.ml.base import _check_X_y, _column_mean

        X, y = _check_X_y(X, y)
        assert X.dtype == y.dtype
        self.mean_, self.y_mean_ = _column_mean(X), y.mean()
        self.w_ = (X - self.mean_).T @ (y - self.y_mean_) / (X**2).sum()
        return self

    def predict(self, X):
        from lunarlearn.core import Tensor
        from lunarlearn.ml.base import _check_fitted, _check_X

        _check_fitted(self, self.mean_)
        X = _check_X(X, len(self.mean_))
        return Tensor._from_result((X - self.mean_) @ self.w_ + self.y_mean_)


class _Classifier(Estimator, ClassifierMixin):
    """The class with the nearest mean."""

    classes_ = None

    def fit(self, X, y):
        from lunarlearn.core.backend import backend
        from lunarlearn.ml.base import _check_X_y, _column_mean, _encode_labels

        X, y = _check_X_y(X, y, labels=True)
        self.classes_, codes = _encode_labels(y)
        means = [_column_mean(X[codes == c]) for c in range(len(self.classes_))]
        self.means_ = backend.xp.stack(means)
        return self

    def predict(self, X):
        from lunarlearn.core import Tensor
        from lunarlearn.ml.base import _check_fitted, _check_X

        _check_fitted(self, self.classes_)
        X = _check_X(X, self.means_.shape[1])
        distances = ((X[:, None] - self.means_) ** 2).sum(axis=2)
        return Tensor._from_result(self.classes_[distances.argmin(axis=1)])


class _Clusterer(Estimator, ClusterMixin):
    """Two halves around the mean of the first feature."""

    mean_ = None

    def fit(self, X):
        from lunarlearn.ml.base import _check_X, _column_mean

        self.mean_ = _column_mean(_check_X(X))
        return self

    def predict(self, X):
        from lunarlearn.core import Tensor
        from lunarlearn.ml.base import _check_fitted, _check_X

        _check_fitted(self, self.mean_)
        X = _check_X(X, len(self.mean_))
        return Tensor._from_result((X[:, 0] > self.mean_[0]).astype("int64"))


_X = checks._X
_Y = _X[:, 0] - 0.02 * _X[:, 1]
_LABELS = np.array([1, 0, 2, 1, 0, 2])
_DEVICE = {"check_model_device": "K-702"}
_CONTRACTS = [
    Contract("Regressor", _Regressor, checks.REGRESSION, _X, _Y, xfail=_DEVICE),
    Contract("Classifier", _Classifier, checks.CLASSIFICATION, _X, _LABELS, xfail=_DEVICE),
    Contract("Clusterer", _Clusterer, checks.CLUSTERING, _X, xfail=_DEVICE),
]


@pytest.mark.parametrize(("contract", "check"), contract_params(_CONTRACTS, CPU_CHECKS))
def test_shared_functions_meet_the_contract(lunar, contract, check):
    check(contract, lunar)


@pytest.mark.gpu
@pytest.mark.parametrize(("contract", "check"), contract_params(_CONTRACTS, GPU_CHECKS))
def test_shared_functions_meet_the_contract_gpu(lunar, gpu, contract, check):
    check(contract, lunar)


# ======================================================
# Dtypes and devices
# ======================================================
@pytest.mark.filterwarnings("ignore:overflow encountered in cast")
def test_values_too_large_for_the_backend_dtype(lunar):
    # 1e39 is finite in float64 and infinite in float32, so the check must follow the conversion.
    lunar.set_dtype("float32")
    large = _X.copy()
    large[2, 1] = 1e39
    model = _Regressor().fit(_X, _Y)
    for call in (
        lambda: _Regressor().fit(large, _Y),
        lambda: _Regressor().fit(_X, large[:, 1]),
        lambda: model.predict(large),
    ):
        with pytest.raises(ValueError, match="too large for float32"):
            call()


@pytest.mark.parametrize("container", ["numpy", "list"])
def test_score_keeps_large_labels(lunar, container):
    # In float32 both labels would become 2**24, and every prediction would be correct.
    lunar.set_dtype("float32")
    labels = np.array([2**24, 2**24 + 1] * 3)
    model = _Classifier().fit(_X, labels)
    wrong = labels[::-1].copy()
    expected = float((model.predict(_X).numpy() == wrong).mean())
    assert expected < 1
    assert model.score(_X, wrong if container == "numpy" else wrong.tolist()) == expected


@pytest.mark.gpu
@pytest.mark.parametrize("container", ["tensor", "cupy"])
def test_mixins_reject_X_on_another_device(lunar, gpu, container):
    from lunarlearn.core import Tensor

    X = Tensor(_X, device="gpu") if container == "tensor" else gpu.asarray(_X)
    for call in (
        lambda: _Regressor().fit(_X, _Y).score(X, _Y),
        lambda: _Clusterer().fit_predict(X),
    ):
        with pytest.raises(RuntimeError, match=r"\.to\(|use_[cg]pu"):
            call()
