"""The contract checks accept correct estimators and detect damaged ones.

F5.3 registers only preprocessing, so nothing else would run the checks for the other tasks.
"""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, r2_score

from tests.ml import contract_checks as checks
from tests.ml.contract_checks import CPU_CHECKS, GPU_CHECKS, Contract, contract_params


# ======================================================
# Small estimators that meet the contract
# ======================================================
class _Reference:
    """Input checks from D-139 on the active backend."""

    def _array(self, values, dtype=None):
        from lunarlearn.core import Tensor
        from lunarlearn.core.backend import backend

        device = backend.get_device()
        source = values.data if isinstance(values, Tensor) else values
        is_native = isinstance(values, Tensor) or backend.is_array(source)
        # NumPy arrays and lists are host input for any backend. Tensors and CuPy arrays are not.
        moved = isinstance(values, Tensor) and values.device != device
        if moved or (is_native and backend.device_of(source) == "gpu" and device == "cpu"):
            raise RuntimeError(f"Data must be on {device}. Move them with Tensor.to(device).")
        array = backend.xp.asarray(source)
        if not backend.xp.isfinite(array).all():
            raise ValueError("Data contain NaN or infinity.")
        return array if dtype is None else array.astype(dtype)

    def _matrix(self, X, fitting=False):
        from lunarlearn.core.backend import backend

        device = backend.get_device()
        if not fitting and not hasattr(self, "d"):
            raise RuntimeError("Call fit first.")
        if not fitting and self.device != device:
            raise RuntimeError(f"Fitted on {self.device}, not {device}. Call use_{self.device}().")
        X = self._array(X, backend.DTYPE)
        X = X.reshape(-1, 1) if X.ndim == 1 else X
        if X.ndim != 2 or X.size == 0:
            raise ValueError(f"X must be a nonempty (n, d) matrix, got {X.shape}.")
        if fitting:
            self.d, self.device = X.shape[1], device
        elif X.shape[1] != self.d:
            raise ValueError(f"Expected {self.d} features, got {X.shape[1]}.")
        return X

    def _vector(self, y, n):
        y = self._array(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.shape != (n,):
            raise ValueError(f"y must have shape ({n},), got {y.shape}.")
        return y

    def _result(self, values):
        from lunarlearn.core import Tensor

        return Tensor(values, dtype=values.dtype)


class _Regressor(_Reference):
    def fit(self, X, y):
        X = self._matrix(X, fitting=True)
        y = self._vector(y, len(X)).astype(X.dtype)
        self.x_mean, self.y_mean = X.mean(axis=0), y.mean()
        self.w = (X - self.x_mean).T @ (y - self.y_mean) / (X**2).sum()
        return self

    def predict(self, X):
        return self._result((self._matrix(X) - self.x_mean) @ self.w + self.y_mean)

    def score(self, X, y):
        predictions = self.predict(X).data
        y = self._vector(y, len(predictions))
        return float(r2_score(*(checks._as_numpy(values) for values in (y, predictions))))


class _Classifier(_Reference):
    def fit(self, X, y):
        from lunarlearn.core.backend import backend

        xp = backend.xp
        X = self._matrix(X, fitting=True)
        y = self._vector(y, len(X))
        if y.dtype.kind == "f":
            if (y != xp.rint(y)).any():
                raise ValueError("Labels must be whole numbers.")
            y = y.astype(xp.int64)
        self.classes_ = xp.unique(y)
        self.means = xp.stack([X[y == label].mean(axis=0) for label in self.classes_])
        return self

    def predict(self, X):
        distances = ((self._matrix(X)[:, None] - self.means) ** 2).sum(axis=2)
        return self._result(self.classes_[distances.argmin(axis=1)])

    def score(self, X, y):
        predictions = self.predict(X).data
        y = self._vector(y, len(predictions))
        return float(accuracy_score(*(checks._as_numpy(values) for values in (y, predictions))))


class _Clusterer(_Reference):
    def fit(self, X):
        self.center = self._matrix(X, fitting=True).mean(axis=0)
        return self

    def predict(self, X):
        return self._result((self._matrix(X)[:, 0] > self.center[0]).astype("int64"))

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)


class _Transformer(_Reference):
    def fit(self, X):
        self.center = self._matrix(X, fitting=True).mean(axis=0)
        return self

    def transform(self, X):
        return self._result(self._matrix(X) - self.center)

    def inverse_transform(self, X):
        return self._result(self._matrix(X) + self.center)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


_X = checks._X
_LABELS = np.array([1, 0, 2, 1, 0, 2])


def _contract(estimator, name=None):
    options = {
        _Regressor: (checks.REGRESSION, _X[:, 0] - 0.02 * _X[:, 1], ("predict",)),
        _Classifier: (checks.CLASSIFICATION, _LABELS, ("predict",)),
        _Clusterer: (checks.CLUSTERING, None, ("predict",)),
        _Transformer: (checks.TRANSFORMATION, None, ("transform", "inverse_transform")),
    }
    base = next(base for base in options if issubclass(estimator, base))
    task, y, methods = options[base]
    return Contract(name or base.__name__[1:], estimator, task, _X, y, methods=methods)


_CONTRACTS = [_contract(cls) for cls in (_Regressor, _Classifier, _Clusterer, _Transformer)]


@pytest.mark.parametrize(("contract", "check"), contract_params(_CONTRACTS, CPU_CHECKS))
def test_checks_accept_correct_estimators(lunar, contract, check):
    check(contract, lunar)


@pytest.mark.gpu
@pytest.mark.parametrize(("contract", "check"), contract_params(_CONTRACTS, GPU_CHECKS))
def test_gpu_checks_accept_correct_estimators(lunar, gpu, contract, check):
    check(contract, lunar)


# ======================================================
# Damaged estimators
# ======================================================
def _flattened_y(self, y, n):
    return self._array(y).reshape(-1)[:n]


def _writing_fit(base):
    def fit(self, X, *y):
        base.fit(self, X, *y)
        X.data[0, 0] += 1
        return self

    return fit


def _outside_int64(self, X):
    return self._result(_Clusterer.predict(self, X).data.astype(float))


def _y_as_argument(self, X, y=None):
    return self.fit(X).predict(X) if y is None else self.fit(X, y).predict(X)


def _unchecked_features(self, X, fitting=False):
    X = self._array(X, "float64")
    self.d = X.shape[-1]
    return X


def _float_predictions(self, X):
    return self._result(_Classifier.predict(self, X).data.astype(float))


def _with_graph(self, X):
    from lunarlearn.core import Tensor

    return X * 1 if isinstance(X, Tensor) else _Transformer.transform(self, X)


def _stored_data(self, X):
    self._matrix(X, fitting=True)
    self.rows = X.data  # shared with the user
    return self


def _continued_fit(self, X):
    self.center = (getattr(self, "center", 0) + self._matrix(X, fitting=True).mean(axis=0)) / 2
    return self


def _on_any_device(self, X, fitting=False):
    from lunarlearn.core.backend import backend

    if not fitting:
        self.device = backend.get_device()
    return _Reference._matrix(self, X, fitting)


def _moved_model(self, X, fitting=False):
    from lunarlearn.core.backend import backend

    X = _on_any_device(self, X, fitting)
    if not fitting:
        self.center = backend.to_device(self.center, self.device)
    return X


def _error_without_hint(self, X, fitting=False):
    from lunarlearn.core.backend import backend

    if not fitting and self.device != backend.get_device():
        raise RuntimeError("Unsupported array type.")
    return _Reference._matrix(self, X, fitting)


_DAMAGED = [
    (
        _Transformer,
        {"fit": _stored_data, "center": property(lambda self: self.rows.mean(axis=0))},
        checks.check_model_owns_data,
    ),
    (_Transformer, {"fit": _continued_fit}, checks.check_refit),
    (_Regressor, {"_vector": _flattened_y}, checks.check_wrong_y),
    (_Classifier, {"_vector": _flattened_y}, checks.check_wrong_y),
    (_Regressor, {"fit": _writing_fit(_Regressor)}, checks.check_fit_keeps_data),
    (_Transformer, {"fit": _writing_fit(_Transformer)}, checks.check_fit_keeps_data),
    (_Transformer, {"_matrix": _unchecked_features}, checks.check_feature_count),
    (_Transformer, {"_matrix": _unchecked_features}, checks.check_not_fitted),
    (_Transformer, {"transform": _with_graph}, checks.check_no_graph),
    (_Regressor, {"score": lambda self, X, y: (1.0, 1.0)}, checks.check_score),
    (_Classifier, {"score": lambda self, X, y: (1.0, 1.0)}, checks.check_score),
    (_Classifier, {"predict": _float_predictions}, checks.check_labels),
    (_Clusterer, {"predict": _outside_int64}, checks.check_fit_predict),
    (_Clusterer, {"fit_predict": _y_as_argument}, checks.check_fit_predict),
]


@pytest.mark.parametrize(
    ("base", "damage", "check"),
    _DAMAGED,
    ids=[f"{base.__name__[1:]}-{next(iter(d))}-{c.__name__[6:]}" for base, d, c in _DAMAGED],
)
def test_checks_detect_damage(lunar, base, damage, check):
    contract = _contract(type("Damaged", (base,), damage))
    # AssertionError from a check, pytest.raises without an exception, or a crash of the estimator.
    with pytest.raises((AssertionError, pytest.fail.Exception, TypeError, AttributeError)):
        check(contract, lunar)


@pytest.mark.gpu
@pytest.mark.parametrize("damage", [_on_any_device, _moved_model, _error_without_hint])
def test_gpu_checks_detect_damage(lunar, gpu, damage):
    contract = _contract(type("Damaged", (_Transformer,), {"_matrix": damage}))
    # A TypeError comes from CuPy, which cannot subtract a NumPy array.
    with pytest.raises((AssertionError, pytest.fail.Exception, TypeError)):
        checks.check_model_device(contract, lunar)


def _wrong_cupy_arrays(self, values, dtype=None):
    from lunarlearn.core import Tensor
    from lunarlearn.core.backend import backend

    array = _Reference._array(self, values, dtype)
    source_is_cupy = not isinstance(values, Tensor) and backend.is_array(values)
    # Reversed features, as if the memory of the array had another order.
    if source_is_cupy and backend.device_of(values) == "gpu" and array.ndim == 2:
        return array[:, ::-1]
    return array


@pytest.mark.gpu
def test_gpu_checks_detect_misread_cupy_arrays(lunar, gpu):
    # Tensors, NumPy arrays and lists are read correctly, so only the containers show the damage.
    contract = _contract(type("Damaged", (_Transformer,), {"_array": _wrong_cupy_arrays}))
    checks.check_gpu_matches_cpu(contract, lunar)
    lunar.use_cpu()
    with pytest.raises(AssertionError):
        checks.check_gpu_input_containers(contract, lunar)


def test_wrong_check_name_in_the_registry():
    contract = Contract("typo", _Clusterer, checks.CLUSTERING, _X, xfail={"check_typo": "K-000"})
    with pytest.raises(ValueError, match="check_typo"):
        contract_params([contract], CPU_CHECKS)
