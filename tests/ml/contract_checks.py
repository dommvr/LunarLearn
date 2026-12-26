"""Shared input and output contract of the lunarlearn.ml estimators (D-139).

REGISTRY holds one Contract per estimator configuration. tests/ml/test_base.py runs every
check that applies to the task of the entry. To cover a new family, add its entries here.
Known failures go to the `xfail` field: {name of the check: number of the problem}.
"""

import importlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, r2_score

from tests.helpers import _as_numpy

REGRESSION, CLASSIFICATION = "regression", "classification"
CLUSTERING, TRANSFORMATION = "clustering", "transformation"
TASKS = (REGRESSION, CLASSIFICATION, CLUSTERING, TRANSFORMATION)
SUPERVISED = (REGRESSION, CLASSIFICATION)

# These texts come from NumPy, CuPy or Python when a bad shape gets deep into the computation.
# They do not tell the user which argument is wrong, so they do not count as input checks.
_ACCIDENTAL = re.compile(
    r"broadcast|unpack|reduction operation|cannot reshape|core dimension|not aligned|"
    r"axes don't match|must match exactly|need at least one array",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Contract:
    """One estimator configuration and the data for its contract checks.

    Args:
        name (str): Test id, unique in the registry.
        estimator (str or type): Path below lunarlearn.ml, e.g. "tree.DecisionTreeClassifier".
            Tests of the checks themselves pass a class.
        task (str): One of TASKS. It selects the checks.
        X (np.ndarray): Training data (n, d), float64 or integers for labels.
        y (np.ndarray or None): Targets (n,), only for regression and classification.
        kwargs (dict): Constructor arguments.
        methods (tuple[str, ...]): Methods that map data to a Tensor.
        n_features (int or None): None if fit accepts any number of columns, otherwise
            the only number it accepts.
        allows_nan (bool): Whether NaN marks a missing value. Infinity is never allowed.
        rtol, atol (float): Tolerances for the same computation in float32 on two devices.
        skip (frozenset[str]): Checks that make no sense for the estimator. Give the
            reason in a comment next to the entry.
        xfail (dict[str, str]): Checks that fail because of a known problem.
    """

    name: str
    estimator: str | type
    task: str
    X: np.ndarray
    y: np.ndarray | None = None
    kwargs: dict = field(default_factory=dict)
    methods: tuple[str, ...] = ("predict",)
    n_features: int | None = None
    allows_nan: bool = False
    rtol: float = 1e-4
    atol: float = 1e-5
    skip: frozenset = frozenset()
    xfail: dict = field(default_factory=dict)

    def build(self):
        """Create a new estimator and restart the random generators."""
        import lunarlearn.core as core

        core.set_seed(0)
        if isinstance(self.estimator, type):
            return self.estimator(**self.kwargs)
        module, _, name = self.estimator.rpartition(".")
        return getattr(importlib.import_module(f"lunarlearn.ml.{module}"), name)(**self.kwargs)

    def fit(self, X, y=None):
        """Fit a new estimator, passing y only to estimators that need it."""
        return self.build().fit(X, y) if self.task in SUPERVISED else self.build().fit(X)

    def targets(self, make):
        """Return y in the given container, or None without targets."""
        return None if self.y is None else make(self.y)

    def fitted(self):
        """Fit on tensors, so that conversion of other inputs cannot hide the checked property."""
        return self.fit(_tensor(self.X), self.targets(_tensor))


# ======================================================
# Helpers
# ======================================================
def _tensor(values, **kwargs):
    from lunarlearn.core import Tensor

    # Keep the dtype of labels. Real data follows the dtype of the backend.
    values = np.asarray(values)
    if values.dtype.kind in "iu":
        kwargs.setdefault("dtype", values.dtype)
    return Tensor(values, **kwargs)


def _output(result):
    """Check that the result is a Tensor on the active backend and copy it to NumPy."""
    from lunarlearn.core import Tensor
    from lunarlearn.core.backend import backend

    assert isinstance(result, Tensor), f"Expected a Tensor, got {type(result).__name__}"
    assert result.device == backend.get_device()
    assert not result.requires_grad
    assert not result._prev
    return np.array(_as_numpy(result))


def _method_input(contract, estimator, method, X):
    """inverse_transform reads the output of transform, the other methods read X."""
    return estimator.transform(X) if method == "inverse_transform" else X


def _outputs(contract, estimator, X):
    return {
        method: _output(getattr(estimator, method)(_method_input(contract, estimator, method, X)))
        for method in contract.methods
    }


def _assert_same(actual, expected, *, rtol=1e-12, atol=1e-12, same_dtype=True):
    assert actual.keys() == expected.keys()
    for method, values in expected.items():
        assert actual[method].shape == values.shape, method
        assert not same_dtype or actual[method].dtype == values.dtype, method
        np.testing.assert_allclose(actual[method], values, rtol=rtol, atol=atol, err_msg=method)


def _columns(values, count):
    """Repeat or drop columns, so that the values stay valid, e.g. for encoders."""
    return values[:, np.arange(count) % values.shape[1]]


def assert_rejects(call, *args):
    """Require a ValueError that describes the input instead of an accidental array error."""
    with pytest.raises(ValueError) as info:
        call(*args)
    message = str(info.value)
    assert message
    assert not _ACCIDENTAL.search(message), f"The message does not describe the input: {message}"


def assert_rejects_device(call, *args):
    """Require a RuntimeError with a hint how to move the data or change the backend."""
    with pytest.raises(RuntimeError, match=r"\.to\(|use_[cg]pu"):
        call(*args)


# ======================================================
# Checks for all estimators
# ======================================================
def check_input_containers(contract, lunar):
    """Tensor, NumPy array and list give the same Tensor."""
    expected = _outputs(contract, contract.fitted(), _tensor(contract.X))
    for make in (np.array, np.ndarray.tolist):
        estimator = contract.fit(make(contract.X), contract.targets(make))
        _assert_same(_outputs(contract, estimator, make(contract.X)), expected)


def check_integer_data(contract, lunar):
    """Integer X is converted to real numbers, so means and distances keep their fractions."""
    values = np.rint(4 * np.nan_to_num(contract.X))
    y = contract.targets(_tensor)
    expected = _outputs(contract, contract.fit(_tensor(values), y), _tensor(values))
    integers = _tensor(values.astype(np.int64))
    actual = _outputs(contract, contract.fit(integers, y), integers)
    # Restored labels have the dtype of the input, so only the values must agree.
    _assert_same(actual, expected, same_dtype=False)


def check_no_graph(contract, lunar):
    """Data are constants: no graph, no gradient, and autograd stays enabled."""
    from lunarlearn.core.backend import backend

    X = _tensor(contract.X, requires_grad=True)
    y = contract.targets(_tensor)
    if contract.task == REGRESSION:
        y = _tensor(contract.y, requires_grad=True)
    actual = _outputs(contract, contract.fit(X, y), X)
    _assert_same(actual, _outputs(contract, contract.fitted(), _tensor(contract.X)))
    assert X.requires_grad and X.grad is None
    assert y is None or y.grad is None
    assert backend.is_grad_enabled()


def check_fit_keeps_data(contract, lunar):
    """fit returns the estimator, and no method changes or shares the arrays of the user."""
    X, y = _tensor(contract.X), contract.targets(_tensor)
    X_before = X.data.copy()
    y_before = None if y is None else y.data.copy()
    estimator = contract.build()
    returned = estimator.fit(X, y) if contract.task in SUPERVISED else estimator.fit(X)
    assert returned is estimator
    np.testing.assert_array_equal(X.data, X_before)
    if y is not None:
        np.testing.assert_array_equal(y.data, y_before)

    for method in contract.methods:
        values = _method_input(contract, estimator, method, X)
        before = values.data.copy()
        result = getattr(estimator, method)(values)
        assert not np.shares_memory(result.data, values.data), method
        np.testing.assert_array_equal(values.data, before)


def check_vector_X(contract, lunar):
    """X of shape (n,) is one feature, like (n, 1), in fit and in the other methods."""
    column = contract.X[:, :1]
    y = contract.targets(_tensor)
    expected_model = contract.fit(_tensor(column), y)
    model = contract.fit(_tensor(column[:, 0]), y)
    for method in contract.methods:
        matrix = _method_input(contract, expected_model, method, _tensor(column))
        expected = _output(getattr(expected_model, method)(matrix))
        actual = {"matrix": _output(getattr(model, method)(matrix))}
        if matrix.ndim == 1 or matrix.shape[1] == 1:
            vector = _tensor(_as_numpy(matrix).reshape(-1))
            actual["vector"] = _output(getattr(model, method)(vector))
        for values in actual.values():
            _assert_same({method: values}, {method: expected})


def check_wrong_dimensions(contract, lunar):
    """Three-dimensional X raises ValueError."""
    y = contract.targets(_tensor)
    assert_rejects(contract.fit, _tensor(contract.X[:, :, None]), y)
    assert_rejects(contract.fit, _tensor(contract.X[None]), y)
    model = contract.fitted()
    for method in contract.methods:
        values = _as_numpy(_method_input(contract, model, method, _tensor(contract.X)))
        values = values.reshape(len(values), -1, 1)
        assert_rejects(getattr(model, method), _tensor(values))


def check_empty_data(contract, lunar):
    """X without samples or without features raises ValueError."""
    y = contract.targets(_tensor)
    no_targets = contract.targets(lambda values: _tensor(values[:0]))
    assert_rejects(contract.fit, _tensor(contract.X[:0]), no_targets)
    assert_rejects(contract.fit, _tensor(contract.X[:, :0]), y)
    model = contract.fitted()
    for method in contract.methods:
        values = _as_numpy(_method_input(contract, model, method, _tensor(contract.X)))
        assert_rejects(getattr(model, method), _tensor(values[:0]))


def check_feature_count(contract, lunar):
    """Every method requires the number of columns seen in fit. One column must not broadcast."""
    model = contract.fitted()
    for method in contract.methods:
        values = _as_numpy(_method_input(contract, model, method, _tensor(contract.X)))
        values = values.reshape(len(values), -1)
        expected = values.shape[1]
        for count in {1, expected - 1, expected + 1, 2 * expected} - {0, expected}:
            assert_rejects(getattr(model, method), _tensor(_columns(values, count)))
        if expected > 1:
            # A vector is one feature, not one sample or a flattened matrix.
            assert_rejects(getattr(model, method), _tensor(values[0]))
            assert_rejects(getattr(model, method), _tensor(values.reshape(-1)))
    if contract.n_features is not None:
        wrong = _columns(contract.X, contract.n_features + 1)
        assert_rejects(contract.fit, _tensor(wrong), contract.targets(_tensor))


def check_non_finite_data(contract, lunar):
    """NaN and infinity raise ValueError in X and in y."""
    model = contract.fitted()
    y = contract.targets(_tensor)
    for value in (np.nan, np.inf, -np.inf):
        if np.isnan(value) and contract.allows_nan:
            continue
        X = contract.X.astype(np.float64)
        X[1, -1] = value
        assert_rejects(contract.fit, _tensor(X), y)
        for method in contract.methods:
            values = _method_input(contract, model, method, _tensor(contract.X))
            values = np.array(_as_numpy(values), dtype=np.float64)
            values.reshape(-1)[1] = value
            assert_rejects(getattr(model, method), _tensor(values))
        if contract.y is not None:
            targets = contract.y.astype(np.float64)
            targets[1] = value
            assert_rejects(contract.fit, _tensor(contract.X), _tensor(targets))


def check_not_fitted(contract, lunar):
    """Every method needs fit first."""
    X = _tensor(contract.X)
    for method in contract.methods:
        with pytest.raises(RuntimeError, match=r"(?i)\bfit"):
            getattr(contract.build(), method)(X)


def check_model_owns_data(contract, lunar):
    """Changing the training arrays after fit does not change the model, e.g. stored neighbors."""
    X, y = _tensor(contract.X), contract.targets(_tensor)
    model = contract.fit(X, y)
    expected = _outputs(contract, model, _tensor(contract.X))
    for tensor in (X, y):
        if tensor is not None:
            tensor.data[:] = tensor.data[::-1].copy() + 1
    _assert_same(_outputs(contract, model, _tensor(contract.X)), expected)


def check_refit(contract, lunar):
    """A second fit starts from the beginning, also with another number of features."""
    import lunarlearn.core as core

    X, y = _tensor(contract.X), contract.targets(_tensor)
    expected = _outputs(contract, contract.fitted(), X)
    count = contract.X.shape[1]
    for columns in (count, count + 1) if contract.n_features is None else (count,):
        other = _tensor(_columns(contract.X, columns)[::-1] + 1)
        model = contract.fit(other, contract.targets(lambda values: _tensor(values + 1)))
        core.set_seed(0)
        model.fit(*((X, y) if contract.task in SUPERVISED else (X,)))
        _assert_same(_outputs(contract, model, X), expected)


# ======================================================
# Checks for one task
# ======================================================
def check_column_y(contract, lunar):
    """y of shape (n, 1) works like (n,)."""
    X = _tensor(contract.X)
    model = contract.fit(X, _tensor(contract.y[:, None]))
    expected = contract.fitted()
    _assert_same(_outputs(contract, model, X), _outputs(contract, expected, X))
    score = model.score(X, _tensor(contract.y[:, None]))
    assert score == pytest.approx(expected.score(X, _tensor(contract.y)), rel=1e-12)


def check_wrong_y(contract, lunar):
    """Several target columns must not be flattened, and X and y must have equal lengths."""
    X, model = _tensor(contract.X), contract.fitted()
    wrong = (
        np.stack([contract.y, contract.y], axis=1),
        contract.y[None],
        contract.y[:, None, None],
        contract.y[:-1],
        np.append(contract.y, contract.y[:1]),
        contract.y[:0],
    )
    for y in wrong:
        assert_rejects(contract.fit, X, _tensor(y))
        assert_rejects(model.score, X, _tensor(y))


def check_score(contract, lunar):
    """score is a Python float, equal to accuracy or R^2 from scikit-learn."""
    metric = accuracy_score if contract.task == CLASSIFICATION else r2_score
    model = contract.fitted()
    expected = metric(contract.y, _output(model.predict(_tensor(contract.X))))
    for make in (_tensor, np.array, np.ndarray.tolist):
        score = model.score(make(contract.X), make(contract.y))
        assert type(score) is float
        assert score == pytest.approx(expected, rel=1e-10, abs=1e-12)


LABELS = {"zero_one": (0, 1), "signed": (-1, 1), "gaps": (2, 5, 9)}


def check_labels(contract, lunar):
    """Classes are arbitrary integers. Predictions keep their dtype, and whole floats give int64."""
    codes = np.unique(contract.y, return_inverse=True)[1]
    X = _tensor(contract.X)
    for labels in LABELS.values():
        values = np.array(labels)[codes % len(labels)]
        # The same partition with codes 0, 1, ... must give the same classes.
        reference = contract.fit(X, _tensor(codes % len(labels)))
        expected = np.array(labels)[_output(reference.predict(X)).astype(np.int64)]
        for dtype in (np.int32, np.int64, np.float64):
            y = values.astype(dtype)
            for make in (np.array, lambda array: _tensor(array, dtype=array.dtype)):
                model = contract.fit(X, make(y))
                np.testing.assert_array_equal(_as_numpy(model.classes_), np.unique(values))
                predictions = _output(model.predict(X))
                assert predictions.dtype == (np.int64 if dtype is np.float64 else dtype)
                np.testing.assert_array_equal(predictions, expected)
                score = model.score(X, make(y))
                assert type(score) is float
                assert score == pytest.approx(accuracy_score(values, expected), rel=1e-12)


def check_fractional_labels(contract, lunar):
    """Fractional targets are not classes."""
    y = contract.y + 0.5
    for make in (_tensor, np.array, np.ndarray.tolist):
        assert_rejects(contract.fit, _tensor(contract.X), make(y))


def check_fit_predict(contract, lunar):
    """fit_predict ignores y and returns int64 cluster numbers."""
    X = _tensor(contract.X)
    expected = _output(contract.fitted().predict(X))
    assert expected.dtype == np.int64
    for args in ((X,), (X, None), (X, _tensor(np.arange(len(contract.X)))), (X, [1, 2])):
        actual = _output(contract.build().fit_predict(*args))
        _assert_same({"fit_predict": actual}, {"fit_predict": expected})


def check_fit_transform(contract, lunar):
    """fit_transform(X) equals fit(X).transform(X)."""
    X = _tensor(contract.X)
    expected = _output(contract.fitted().transform(X))
    actual = _output(contract.build().fit_transform(X))
    _assert_same({"fit_transform": actual}, {"fit_transform": expected})


# ======================================================
# GPU checks
# ======================================================
def check_gpu_matches_cpu(contract, lunar):
    """Tensors on the GPU give GPU results that match float32 results on the CPU."""
    lunar.set_dtype("float32")
    expected = _outputs(contract, contract.fitted(), _tensor(contract.X))
    lunar.use_gpu(warmup=False)
    actual = _outputs(contract, contract.fitted(), _tensor(contract.X))
    _assert_same(actual, expected, rtol=contract.rtol, atol=contract.atol)


def check_gpu_input_containers(contract, lunar):
    """CuPy arrays and host data, i.e. NumPy arrays and lists, work on the GPU like tensors.

    The reference is computed on the GPU too, because the same seed gives random models other
    draws on the CPU (D-155).
    """
    import cupy

    lunar.set_dtype("float32")
    lunar.use_gpu(warmup=False)
    expected = _outputs(contract, contract.fitted(), _tensor(contract.X))
    for make in (cupy.asarray, np.array, np.ndarray.tolist):
        estimator = contract.fit(make(contract.X), contract.targets(make))
        actual = _outputs(contract, estimator, make(contract.X))
        _assert_same(actual, expected, rtol=contract.rtol, atol=contract.atol)


def check_device_mismatch(contract, lunar):
    """Data are never moved between devices without a request."""
    from lunarlearn.core.backend import backend

    def rejects_everywhere(wrong, right):
        X, y = right(contract.X), contract.targets(right)
        assert_rejects_device(contract.fit, wrong(contract.X), y)
        if y is not None:
            assert_rejects_device(contract.fit, X, wrong(contract.y))
        model = contract.fit(X, y)
        for method in contract.methods:
            values = _as_numpy(_method_input(contract, model, method, X))
            assert_rejects_device(getattr(model, method), wrong(values))

    def tensor_on(device):
        return lambda values: _tensor(values, device=device)

    import cupy

    rejects_everywhere(tensor_on("gpu"), tensor_on("cpu"))
    rejects_everywhere(cupy.asarray, tensor_on("cpu"))
    lunar.use_gpu(warmup=False)
    assert backend.get_device() == "gpu"
    rejects_everywhere(tensor_on("cpu"), tensor_on("gpu"))


def check_model_device(contract, lunar):
    """A model fitted on one device is not used or moved after a switch to the other one (D-154)."""
    from lunarlearn.core.backend import backend

    lunar.set_dtype("float32")
    switches = {
        "cpu": lambda: lunar.use_gpu(warmup=False),
        "gpu": lunar.use_cpu,
    }
    back = {"cpu": lunar.use_cpu, "gpu": lambda: lunar.use_gpu(warmup=False)}
    for device, switch in switches.items():
        back[device]()
        # Lists follow the active backend, so only the model can be on the wrong device.
        model = contract.fit(contract.X.tolist(), contract.targets(np.ndarray.tolist))
        inputs, expected = {}, {}
        for method in contract.methods:
            values = _method_input(contract, model, method, contract.X.tolist())
            inputs[method] = _as_numpy(values).tolist()
            expected[method] = _output(getattr(model, method)(inputs[method]))

        switch()
        assert backend.get_device() != device
        for method in contract.methods:
            with pytest.raises(RuntimeError, match=r"use_[cg]pu|\bfit\b") as info:
                getattr(model, method)(inputs[method])
            # "Not fitted" has a hint too, but it does not name the devices.
            message = str(info.value).lower()
            assert "cpu" in message and "gpu" in message, message

        # The hint works: the model is unchanged on its own device.
        back[device]()
        actual = {method: _output(getattr(model, method)(inputs[method])) for method in inputs}
        _assert_same(actual, expected)


# Check -> tasks to which it applies.
CPU_CHECKS: dict[Callable, tuple[str, ...]] = {
    check_input_containers: TASKS,
    check_integer_data: TASKS,
    check_no_graph: TASKS,
    check_fit_keeps_data: TASKS,
    check_vector_X: TASKS,
    check_wrong_dimensions: TASKS,
    check_empty_data: TASKS,
    check_feature_count: TASKS,
    check_non_finite_data: TASKS,
    check_not_fitted: TASKS,
    check_model_owns_data: TASKS,
    check_refit: TASKS,
    check_column_y: SUPERVISED,
    check_wrong_y: SUPERVISED,
    check_score: SUPERVISED,
    check_labels: (CLASSIFICATION,),
    check_fractional_labels: (CLASSIFICATION,),
    check_fit_predict: (CLUSTERING,),
    check_fit_transform: (TRANSFORMATION,),
}
GPU_CHECKS: dict[Callable, tuple[str, ...]] = {
    check_gpu_matches_cpu: TASKS,
    check_gpu_input_containers: TASKS,
    check_device_mismatch: TASKS,
    check_model_device: TASKS,
}


def contract_params(contracts, checks):
    """Return one pytest parameter (contract, check) for every check that applies."""
    names = {check.__name__ for check in (*CPU_CHECKS, *GPU_CHECKS)}
    params = []
    for contract in contracts:
        unknown = (set(contract.xfail) | contract.skip) - names
        if unknown:
            raise ValueError(f"{contract.name}: unknown checks {sorted(unknown)}")
        for check, tasks in checks.items():
            name = check.__name__
            if contract.task not in tasks or name in contract.skip:
                continue
            reason = contract.xfail.get(name)
            marks = () if reason is None else pytest.mark.xfail(strict=True, reason=reason)
            params.append(
                pytest.param(contract, check, marks=marks, id=f"{contract.name}-{name[6:]}")
            )
    return params


# ======================================================
# Registry
# ======================================================
# Columns with different scales and signs, without ties or constant columns.
_X = np.array(
    [
        [1.5, -20.0, 0.30],
        [-0.5, 35.0, 0.10],
        [2.25, 10.0, -0.70],
        [0.75, -5.0, 0.45],
        [-3.0, 60.0, 0.90],
        [4.0, 15.0, -0.25],
    ]
)
_X_MISSING = _X.copy()
_X_MISSING[[0, 3, 4], [1, 0, 1]] = np.nan
_CATEGORIES = np.array([[5.0], [-3.0], [2.0], [5.0], [9.0], [-3.0]])


def _preprocessing(name, X=_X, methods=("transform",), **options):
    return Contract(name, f"preprocessing.{name}", TRANSFORMATION, X, methods=methods, **options)


def _linear(name, **options):
    return Contract(name, f"linear.{name}", REGRESSION, _X, _X[:, 0] - 0.02 * _X[:, 1] + 2, **options)


_INVERTIBLE = ("transform", "inverse_transform")
# The state of these classes is Python numbers, which are on no device. They work after a
# switch, see test_models_without_arrays_work_on_both_devices.
_WITHOUT_ARRAYS = frozenset({"check_model_device"})
# Bootstrap samples, first centers and first factors come from the generator of the device, so the
# same seed gives other models.
_RANDOM = frozenset({"check_gpu_matches_cpu"})


def _ensemble(name, y, **options):
    task = CLASSIFICATION if name.endswith("Classifier") else REGRESSION
    methods = ("predict", "predict_proba") if task == CLASSIFICATION else ("predict",)
    # A few trees are enough to check inputs, and every node reads values from the GPU.
    kwargs = {"n_estimators": 3}
    return Contract(name, f"ensemble.{name}", task, _X, y, kwargs, methods, **options)


def _clusterer(name, methods=("predict",), **options):
    # Features of similar scale, so that the distance depends on all of them.
    X = _X / [2.0, 30.0, 0.5]
    path = f"cluster.{name}"
    return Contract(name, path, CLUSTERING, X, methods=methods, skip=_RANDOM, **options)


def _decomposition(name):
    X = _X / [2.0, 30.0, 0.5]
    path = f"decomp.{name}"
    return Contract(name, path, TRANSFORMATION, X, methods=_INVERTIBLE)


def _classifier(path, X=_X, **options):
    name = path.rpartition(".")[2]
    y = np.array([1, 0, 2, 1, 0, 2])
    methods = ("predict", "predict_proba")
    return Contract(name, path, CLASSIFICATION, X, y, methods=methods, **options)


# Identifiers of 4 users and 3 items, with one pair repeated.
_PAIRS = np.array([[0, 2], [3, 0], [1, 1], [2, 0], [3, 2], [0, 1], [1, 1], [2, 2]])


def _recommender(name):
    y = np.array([4.5, 1.0, 3.0, 2.0, 5.0, 3.5, 2.5, 1.5])
    # Large first factors and steps, so that the predictions depend on every rating.
    kwargs = {"n_factors": 3, "init_std": 0.5, "lr": 0.05, "n_epochs": 5}
    # A vector (n,) is not a list of pairs, see test_vector_of_pairs_is_rejected.
    skip = _RANDOM | {"check_vector_X"}
    path = f"recommender.{name}"
    return Contract(name, path, REGRESSION, _PAIRS, y, kwargs, n_features=2, skip=skip)


REGISTRY = (
    _preprocessing("StandardScaler", methods=_INVERTIBLE),
    _preprocessing("MinMaxScaler", methods=_INVERTIBLE),
    _preprocessing("MaxAbsScaler", methods=_INVERTIBLE),
    _preprocessing("RobustScaler", methods=_INVERTIBLE),
    _preprocessing("PolynomialFeatures", skip=_WITHOUT_ARRAYS),
    _preprocessing("Normalizer", skip=_WITHOUT_ARRAYS),
    _preprocessing("Binarizer", skip=_WITHOUT_ARRAYS),
    _preprocessing("Imputer", X=_X_MISSING, allows_nan=True),
    _preprocessing("OneHotEncoder", X=_CATEGORIES, n_features=1),
    _preprocessing(
        "LabelEncoder",
        X=_CATEGORIES.astype(np.int64),
        methods=_INVERTIBLE,
        n_features=1,
    ),
    _linear("LinearRegression"),
    _linear("RidgeRegression", kwargs={"alpha": 0.5}),
    _linear("LassoRegression", kwargs={"alpha": 0.05}),
    _linear("ElasticNetRegression", kwargs={"alpha": 0.05, "l1_ratio": 0.4}),
    Contract(
        "LogisticRegression",
        "linear.LogisticRegression",
        CLASSIFICATION,
        # Gradient descent with the default lr=0.1 needs features of similar scale.
        _X / [2.0, 30.0, 0.5],
        np.array([1, 0, 2, 1, 0, 2]),
        kwargs={"max_iter": 20},
        methods=("predict", "predict_proba"),
    ),
    Contract(
        "DecisionTreeClassifier",
        "tree.DecisionTreeClassifier",
        CLASSIFICATION,
        _X,
        np.array([1, 0, 2, 1, 0, 2]),
        methods=("predict", "predict_proba"),
    ),
    Contract(
        "DecisionTreeRegressor",
        "tree.DecisionTreeRegressor",
        REGRESSION,
        _X,
        _X[:, 0] - 0.02 * _X[:, 1] + 2,
        # Leaves of two samples: their means show errors that single samples would hide.
        kwargs={"min_samples_leaf": 2},
    ),
    _ensemble("RandomForestClassifier", np.array([1, 0, 2, 1, 0, 2]), skip=_RANDOM),
    _ensemble("RandomForestRegressor", _X[:, 0] - 0.02 * _X[:, 1] + 2, skip=_RANDOM),
    _ensemble("GradientBoostingClassifier", np.array([1, 0, 0, 1, 0, 1])),
    _ensemble("GradientBoostingRegressor", _X[:, 0] - 0.02 * _X[:, 1] + 2),
    _ensemble("AdaBoostClassifier", np.array([1, 0, 2, 1, 0, 2])),
    _ensemble("AdaBoostRegressor", _X[:, 0] - 0.02 * _X[:, 1] + 2, skip=_RANDOM),
    _classifier("naive_bayes.GaussianNB"),
    _classifier("naive_bayes.BernoulliNB"),
    # Counts of words must not be negative.
    _classifier("naive_bayes.MultinomialNB", X=np.abs(_X)),
    _classifier("neighbors.KNNClassifier", kwargs={"n_neighbors": 3}),
    Contract(
        "KNNRegressor",
        "neighbors.KNNRegressor",
        REGRESSION,
        _X,
        _X[:, 0] - 0.02 * _X[:, 1] + 2,
        kwargs={"n_neighbors": 3},
    ),
    Contract(
        "LinearSVC",
        "svm.LinearSVC",
        CLASSIFICATION,
        # Gradient descent needs features of similar scale.
        _X / [2.0, 30.0, 0.5],
        np.array([1, 0, 2, 1, 0, 2]),
        kwargs={"lr": 0.1, "n_epochs": 20},
        methods=("predict", "decision_function"),
    ),
    Contract(
        "LinearSVR",
        "svm.LinearSVR",
        REGRESSION,
        _X / [2.0, 30.0, 0.5],
        _X[:, 0] - 0.02 * _X[:, 1] + 2,
        kwargs={"lr": 0.1, "n_epochs": 20},
    ),
    _clusterer("KMeans", kwargs={"n_clusters": 2, "n_init": 2}),
    _clusterer("MiniBatchKMeans", kwargs={"n_clusters": 2, "batch_size": 4, "max_iter": 5}),
    _clusterer(
        "GaussianMixture",
        # Three samples per component in three dimensions have singular covariances.
        kwargs={"n_components": 2, "reg_covar": 0.1, "max_iter": 5},
        methods=("predict", "predict_proba", "score_samples"),
    ),
    Contract(
        "DBSCAN",
        "cluster.DBSCAN",
        CLUSTERING,
        _X / [2.0, 30.0, 0.5],
        # Two clusters and a point of noise.
        kwargs={"eps": 1.6, "min_samples": 2},
        methods=("fit_predict",),
        # There is no predict (test_dbscan.py), and fit_predict replaces the fitted model, so it
        # needs no fit before and accepts another number of features or device.
        skip=frozenset(
            {"check_not_fitted", "check_feature_count", "check_fit_predict", "check_model_device"}
        ),
    ),
    _decomposition("PCA"),
    _decomposition("IncrementalPCA"),
    Contract(
        "LDA",
        "decomp.LDA",
        CLASSIFICATION,
        _X / [2.0, 30.0, 0.5],
        np.array([1, 0, 2, 1, 0, 2]),
        # Six samples in three classes and three dimensions give a nearly singular covariance.
        kwargs={"reg_cov": 0.1},
        methods=("predict", "predict_proba", "transform"),
        # Nothing fixes the sign of the projection. test_lda.py compares the devices without it.
        skip=frozenset({"check_gpu_matches_cpu"}),
    ),
    _recommender("MatrixFactorization"),
    _recommender("BiasedMF"),
)
