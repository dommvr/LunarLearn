"""A fit that ends with NaN or infinity in the model raises ValueError (D-174).

The message names the class and the attribute, and says what to do. A new estimator stays not
fitted, and an estimator fitted before keeps its model. Estimators that cannot get such a state
are listed in WITHOUT_CHECK with the reason.
"""

import importlib
import inspect
import re
from dataclasses import dataclass, field

import numpy as np
import pytest

from tests.helpers import _as_numpy
from tests.ml.contract_checks import REGISTRY

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


# ======================================================
# Cases
# ======================================================
_rng = np.random.default_rng(719)
_CODES = np.arange(60) % 3
# Three separated groups, so that classifiers and clusterings have a stable result.
_X = _rng.normal(size=(60, 3)) + _CODES[:, None] * [4.0, -3.0, 2.0]
_Y = _X @ [1.0, -2.0, 0.5] + 0.1 * _rng.normal(size=60)
# 200 ratings near 300 of 6 users and 5 items, so every user has about 33 ratings in a batch.
_PAIRS = np.stack([_rng.integers(0, 6, 200), _rng.integers(0, 5, 200)], axis=1)
_RATINGS = 300 + 30 * _rng.normal(size=200)


@dataclass(frozen=True)
class Case:
    """An estimator, data that it can fit, and a change that makes the state infinite or NaN.

    scale multiplies X. wrong sets attributes of the estimator, e.g. a learning rate for which
    the training diverges. X and y are the same in both fits.
    """

    path: str
    y: np.ndarray | None = None
    X: np.ndarray = field(default_factory=lambda: _X)
    scale: float = 1.0
    wrong: dict = field(default_factory=dict)
    kwargs: dict = field(default_factory=dict)
    methods: tuple[str, ...] = ("predict",)

    def build(self):
        return _build(self.path, **self.kwargs)

    def fit(self, model):
        import lunarlearn.core as core

        core.set_seed(0)
        return _fit(model, self.X, self.y)

    def fail(self, model):
        """Run the fit that must raise and return the message."""
        for name, value in self.wrong.items():
            setattr(model, name, value)
        with pytest.raises(ValueError) as info:
            _fit(model, self.scale * self.X, self.y)
        # LinAlgError of NumPy is a subclass of ValueError, but it says nothing about the data.
        assert info.type is ValueError
        return str(info.value)

    def outputs(self, model):
        return {name: _as_numpy(getattr(model, name)(_floats(self.X))) for name in self.methods}


def _floats(X):
    """Lists follow the active device. Identifiers stay integers."""
    return X.tolist()


def _build(path, **kwargs):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(f"lunarlearn.ml.{module}"), name)(**kwargs)


def _fit(model, X, y=None):
    return model.fit(_floats(X)) if y is None else model.fit(_floats(X), y.tolist())


_PROBABILITIES = ("predict", "predict_proba")

# Squares of features near 1e20 are near 1e40, and float32 ends at 3.4e38.
_SCALED = [
    Case("linear.LinearRegression", _Y, scale=1e20),
    Case("linear.RidgeRegression", _Y, scale=1e20),
    Case("linear.LassoRegression", _Y, scale=1e20, kwargs={"alpha": 0.01}),
    Case("linear.ElasticNetRegression", _Y, scale=1e20, kwargs={"alpha": 0.01}),
    Case(
        "linear.LogisticRegression",
        _CODES,
        scale=1e20,
        kwargs={"max_iter": 20},
        methods=_PROBABILITIES,
    ),
    Case("naive_bayes.GaussianNB", _CODES, scale=1e20, methods=_PROBABILITIES),
    # The features themselves are added here, not their squares.
    Case(
        "naive_bayes.MultinomialNB", _CODES, X=np.abs(_X), scale=3e37, methods=_PROBABILITIES
    ),
    Case("decomp.PCA", scale=1e20, methods=("transform",)),
    Case("decomp.IncrementalPCA", scale=1e20, methods=("transform",)),
    Case("decomp.LDA", _CODES, scale=1e20, methods=(*_PROBABILITIES, "transform")),
    Case("cluster.KMeans", scale=1e20, kwargs={"n_clusters": 3, "n_init": 2}),
    Case("cluster.MiniBatchKMeans", scale=1e20, kwargs={"n_clusters": 3, "max_iter": 5}),
    Case(
        "cluster.GaussianMixture",
        scale=1e20,
        kwargs={"n_components": 3, "max_iter": 5},
        methods=("predict", "predict_proba", "score_samples"),
    ),
]
# Gradient descent on ordinary data with a step that is too long.
_DIVERGING = [
    Case(
        "linear.LogisticRegression",
        _CODES,
        X=100 * _X,
        kwargs={"lr": 1e-5, "max_iter": 60},
        wrong={"lr": 1e3},
        methods=_PROBABILITIES,
    ),
    # One step multiplies w by 1 - lr * reg = -9.
    Case(
        "svm.LinearSVC",
        _CODES,
        kwargs={"reg": 1.0, "lr": 0.1, "n_epochs": 60},
        wrong={"lr": 10.0},
        methods=("predict", "decision_function"),
    ),
    Case(
        "svm.LinearSVR",
        _Y,
        kwargs={"reg": 1.0, "lr": 0.1, "n_epochs": 60},
        wrong={"lr": 10.0},
    ),
    Case(
        "recommender.MatrixFactorization",
        _RATINGS,
        X=_PAIRS,
        kwargs={"n_factors": 4, "lr": 1e-4, "n_epochs": 20, "batch_size": 200},
        wrong={"lr": 0.5},
    ),
    Case(
        "recommender.BiasedMF",
        _RATINGS,
        X=_PAIRS,
        kwargs={"n_factors": 4, "lr": 1e-3, "n_epochs": 20},
        wrong={"lr": 0.5},
    ),
]
# Subtraction overflows when the one negative sample is far from the mean.
_EXTREMES = np.ones((60, 2))
_EXTREMES[0, 0] = -1
_LIMITS = [
    Case("preprocessing.StandardScaler", X=_EXTREMES, scale=3e38, methods=("transform",)),
    Case("preprocessing.MinMaxScaler", X=_EXTREMES, scale=3e38, methods=("transform",)),
    Case("preprocessing.Imputer", kwargs={"strategy": "constant", "fill_value": 1.0},
         wrong={"fill_value": np.inf}, methods=("transform",)),
    Case("neighbors.BaseKNeighbors", _Y, X=_EXTREMES, scale=3e38, methods=()),
    Case("neighbors.KNNClassifier", _CODES, X=_EXTREMES, scale=3e38, methods=_PROBABILITIES),
    Case("neighbors.KNNRegressor", _Y, X=_EXTREMES, scale=3e38),
]
_CASES = {
    f"{case.path.rpartition('.')[2]}-{kind}": case
    for kind, cases in (("scale", _SCALED), ("lr", _DIVERGING), ("limit", _LIMITS))
    for case in cases
}

_NO_ARITHMETIC = "the state is sorted or selected values of the data"
_FROM_VALUES = "the state is as large as the values of the data, never their squares"
_TREES = "thresholds are values of X and leaves are means of y, scaled before squaring"
WITHOUT_CHECK = {
    "cluster.DBSCAN": "components_ are samples, and labels_ are integers",
    "ensemble.AdaBoostClassifier": _TREES,
    "ensemble.AdaBoostRegressor": _TREES,
    "ensemble.GradientBoostingClassifier": _TREES,
    "ensemble.GradientBoostingRegressor": _TREES + ". Every tree rejects infinite residuals",
    "ensemble.RandomForestClassifier": _TREES,
    "ensemble.RandomForestRegressor": _TREES,
    "naive_bayes.BernoulliNB": "it counts samples, so the data have no influence on the size",
    "preprocessing.Binarizer": "no state from the values",
    "preprocessing.LabelEncoder": _NO_ARITHMETIC,
    "preprocessing.MaxAbsScaler": _NO_ARITHMETIC,
    "preprocessing.Normalizer": "no state from the values",
    "preprocessing.OneHotEncoder": _NO_ARITHMETIC,
    "preprocessing.PolynomialFeatures": "no state from the values",
    "preprocessing.RobustScaler": _FROM_VALUES,
    "tree.DecisionTreeClassifier": _TREES,
    "tree.DecisionTreeRegressor": _TREES,
}


# ======================================================
# Helpers
# ======================================================
def _use(lunar, request, device, dtype="float32"):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)


def _state(model):
    """Return the numbers in the attributes of the model, copied to NumPy."""
    from lunarlearn.core import Parameter, Tensor
    from lunarlearn.core.backend import backend

    state = {}
    for name, value in vars(model).items():
        if isinstance(value, (Tensor, Parameter)) or backend.is_array(value):
            state[name] = np.array(_as_numpy(value))
        elif isinstance(value, (int, float)):
            state[name] = np.array(value)
    return state


def _assert_finite(model):
    state = _state(model)
    assert state
    for name, values in state.items():
        assert np.isfinite(values).all(), name


def _assert_message(message, model, attributes):
    """The class, one of the attributes and all three hints."""
    assert type(model).__name__ in message
    words = set(re.findall(r"\w+", message))
    assert words & set(attributes), message
    assert re.search(r"(?i)scale", message) and {"lr", "float64"} <= words, message


# ======================================================
# The error
# ======================================================
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", _CASES)
def test_error_names_class_attribute_and_solution(lunar, request, name, device):
    _use(lunar, request, device)
    case = _CASES[name]
    fitted = case.fit(case.build())
    _assert_finite(fitted)
    public = [key for key in _state(fitted) if key not in inspect.signature(type(fitted)).parameters]
    model = case.build()
    _assert_message(case.fail(model), model, public)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", _CASES)
def test_new_estimator_stays_not_fitted(lunar, request, name, device):
    _use(lunar, request, device)
    case = _CASES[name]
    model = case.build()
    case.fail(model)
    if case.path == "neighbors.BaseKNeighbors":
        assert model.mean_ is model.X_train is model.y_train is None
    for method in case.methods:
        with pytest.raises(RuntimeError, match="not fitted"):
            getattr(model, method)(_floats(case.X))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", _CASES)
def test_failed_second_fit_keeps_the_model(lunar, request, name, device):
    _use(lunar, request, device)
    case = _CASES[name]
    model = case.fit(case.build())
    outputs, state, objects = case.outputs(model), _state(model), dict(vars(model))
    case.fail(model)

    for method, values in case.outputs(model).items():
        np.testing.assert_array_equal(values, outputs[method], err_msg=method)
    # Every attribute, e.g. inertia_ and n_iter_, belongs to the same model.
    after = _state(model)
    assert after.keys() == state.keys()
    for key in state.keys() - case.wrong.keys():
        np.testing.assert_array_equal(after[key], state[key], err_msg=key)
    for key in objects.keys() - case.wrong.keys():
        assert vars(model)[key] is objects[key], key

    # The next fit starts from the beginning, as in a new estimator.
    for key in case.wrong:
        setattr(model, key, case.kwargs[key])
    case.fit(model)
    for method, values in case.outputs(model).items():
        # The order of additions to repeated indices on the GPU changes the rounding.
        np.testing.assert_allclose(values, outputs[method], rtol=1e-4, atol=1e-6, err_msg=method)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("name", [*_CASES][: len(_SCALED)])
def test_wrong_data_have_their_own_message(lunar, name, value):
    case = _CASES[name]
    model = case.fit(case.build())
    outputs = case.outputs(model)
    X = case.X.copy()
    X[3, 1] = value
    with pytest.raises(ValueError, match="X contains NaN, infinity"):
        _fit(model, X, case.y)
    for method, values in case.outputs(model).items():
        np.testing.assert_array_equal(values, outputs[method], err_msg=method)


# ======================================================
# Single attributes and classes
# ======================================================
# Slope and intercept of y over a feature with a large mean: the slope is near 1e30, and the
# intercept, about -1e9 * 1e30, is outside of float32.
_FAR = 1e9 + 1e3 * np.arange(10.0)[:, None]
_STEEP = 1e33 * np.arange(10.0)
_ZEROS, _UNEQUAL = np.zeros((30, 2)), (np.arange(30) < 4).astype(np.int64)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("path", "X", "y", "kwargs", "attribute"),
    [
        ("linear.LinearRegression", _FAR, _STEEP, {}, "intercept_"),
        ("linear.RidgeRegression", _FAR, _STEEP, {}, "intercept_"),
        ("linear.LassoRegression", _FAR, _STEEP, {"alpha": 0.0}, "intercept_"),
        ("linear.ElasticNetRegression", _FAR, _STEEP, {"alpha": 0.0}, "intercept_"),
        # Features equal to 0 have no gradient, so only b changes.
        ("svm.LinearSVC", _ZEROS, _UNEQUAL, {"lr": 3e37, "n_epochs": 1}, "intercept_"),
        ("svm.LinearSVR", _ZEROS, np.ones(30), {"lr": 3e37, "n_epochs": 1}, "intercept_"),
        # Zero factors have no gradient either.
        (
            "recommender.BiasedMF",
            _PAIRS,
            _RATINGS,
            {"lr": 1e38, "init_std": 0.0, "n_epochs": 1, "batch_size": 200},
            "user_bias",
        ),
    ],
    ids=lambda value: value.rpartition(".")[2] if isinstance(value, str) else "",
)
def test_only_the_intercept_is_infinite(lunar, request, path, X, y, kwargs, attribute, device):
    _use(lunar, request, device)
    model = _build(path, **kwargs)
    with pytest.raises(ValueError) as info:
        _fit(model, X, y)
    _assert_message(str(info.value), model, [attribute])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "name",
    ["LinearRegression", "RidgeRegression", "LassoRegression", "ElasticNetRegression"],
)
def test_infinite_square_of_a_single_feature(lunar, request, name, device):
    # x^T x is infinite, so x^T y / x^T x gives the weight 0. It is finite, but wrong: the correct
    # weight is near 1e-20.
    _use(lunar, request, device)
    with pytest.raises(ValueError, match=name):
        _fit(_build(f"linear.{name}"), 1e20 * _X[:, :1], _X[:, 0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_infinite_variance_of_gaussian_nb(lunar, request, device):
    # The means fit in float32, but the within-class variances exceed 1e72.
    _use(lunar, request, device)
    model = _build("naive_bayes.GaussianNB")
    with pytest.raises(ValueError) as info:
        _fit(model, 3e37 * _X / np.abs(_X).max() + 3e38, _CODES)
    _assert_message(str(info.value), model, ["var_"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["PCA", "LDA", "IncrementalPCA"])
def test_overflow_in_decomposition(lunar, request, name, device):
    # LAPACK raises LinAlgError for infinite matrices, and the GPU returns NaN.
    _use(lunar, request, device)
    model = _build(f"decomp.{name}")
    with pytest.raises(ValueError) as info:
        _fit(model, 3e37 * _X / np.abs(_X).max() + 3e38, _CODES if name == "LDA" else None)
    # PCA squares the singular values after centering with a finite mean.
    attributes = ["explained_variance_"] if name == "PCA" else ["mean_", "cov_"]
    _assert_message(str(info.value), model, attributes)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
# For 3e18 the squares are finite, but not their sum over the samples.
@pytest.mark.parametrize("scale", [3e18, 1e20])
@pytest.mark.parametrize("name", ["KMeans", "MiniBatchKMeans"])
def test_clusters_from_random_samples(lunar, request, name, scale, device):
    _use(lunar, request, device)
    model = _build(f"cluster.{name}", n_clusters=3, init="random")
    with pytest.raises(ValueError) as info:
        _fit(model, scale * _X)
    _assert_message(str(info.value), model, ["cluster_centers_", "inertia_"])
    assert model.cluster_centers_ is None and model.mean_ is None


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_only_the_intercept_of_logistic_regression(lunar, request, device):
    # Lion moves every weight by lr times the sign of its momentum. Features equal to 0 have no
    # gradient, so W stays 0 and b reaches 2 * 2e38 in the second step. With a single sample of
    # class 1 the momentum keeps its sign.
    from lunarlearn.nn.optim.optimizers import Lion

    _use(lunar, request, device)
    model = _build("linear.LogisticRegression", lr=2e38, optim=Lion, max_iter=2, tol=0)
    with pytest.raises(ValueError) as info:
        _fit(model, _ZEROS, (np.arange(30) < 1).astype(np.int64))
    _assert_message(str(info.value), model, ["b"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["KMeans", "MiniBatchKMeans"])
def test_infinite_distance_of_finite_squares(lunar, request, name, device):
    # |x|^2 = 1.44e38 and even the sum 2.9e38 fit in float32, but |x - y|^2 = 5.8e38 does not.
    _use(lunar, request, device)
    model = _build(f"cluster.{name}", n_clusters=2)
    with pytest.raises(ValueError) as info:
        _fit(model, np.array([[-1.2e19], [1.2e19]]))
    _assert_message(str(info.value), model, ["inertia_"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["KMeans", "MiniBatchKMeans"])
def test_infinite_inertia_of_finite_distances(lunar, name):
    # Without iterations the only center is a random sample. For the far one of the ten samples
    # the inertia is 9 * 8.8e37, more than float32 has. For the other ones it is 8.8e37.
    lunar.set_dtype("float32")
    X = np.zeros((10, 1))
    X[0] = 9.4e18
    errors = 0
    for seed in range(60):
        lunar.set_seed(seed)
        model = _build(f"cluster.{name}", n_clusters=1, init="random", max_iter=0)
        if name == "KMeans":
            model.n_init = 1
        try:
            model.fit(X.tolist())
        except ValueError as error:
            _assert_message(str(error), model, ["inertia_"])
            assert model.cluster_centers_ is None
            errors += 1
        else:
            _assert_finite(model)
    assert 0 < errors < 60


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_infinite_parameters_of_gaussian_mixture(lunar, request, device):
    # The data are fine, but reg_covar is infinite in float32.
    _use(lunar, request, device)
    model = _fit(_build("cluster.GaussianMixture", n_components=3, max_iter=3), _X)
    before = _state(model)
    model.reg_covar = 1e39
    with pytest.raises(ValueError) as info:
        _fit(model, _X)
    _assert_message(str(info.value), model, ["weights_", "means_", "covariances_"])
    after = _state(model)
    for key in before.keys() - {"reg_covar"}:
        np.testing.assert_array_equal(after[key], before[key], err_msg=key)


# ======================================================
# IncrementalPCA.partial_fit
# ======================================================
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_failed_first_batch_is_forgotten(lunar, request, device):
    _use(lunar, request, device)
    model = _build("decomp.IncrementalPCA")
    with pytest.raises(ValueError) as info:
        model.partial_fit((1e20 * _X).tolist())
    _assert_message(str(info.value), model, ["cov_", "components_", "explained_variance_"])
    with pytest.raises(RuntimeError, match="not fitted"):
        model.transform(_X.tolist())
    # The number of features is free again.
    model.partial_fit(_X[:, :2].tolist())
    assert model.n_samples_seen_ == 60 and model.n_features_ == 2


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_failed_later_batch_is_forgotten(lunar, request, device):
    _use(lunar, request, device)
    expected = _build("decomp.IncrementalPCA")
    model = _build("decomp.IncrementalPCA")
    for batch in (_X[:20], 1e20 * _X[20:40], _X[40:]):
        if np.abs(batch).max() < 1e6:
            expected.partial_fit(batch.tolist())
            model.partial_fit(batch.tolist())
        else:
            with pytest.raises(ValueError, match="IncrementalPCA"):
                model.partial_fit(batch.tolist())
        assert model.n_samples_seen_ == expected.n_samples_seen_
        after = _state(model)
        for key, values in _state(expected).items():
            np.testing.assert_array_equal(after[key], values, err_msg=key)


# ======================================================
# No false errors
# ======================================================
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", ["PCA", "IncrementalPCA", "LDA"])
def test_constant_data_after_a_failed_computation(lunar, gpu, name, dtype):
    # eigh of cuSOLVER reads memory that was never set if the matrix has only zeros. Here an
    # infinite matrix leaves NaN in this memory first. Covariances near 1e-40 become 0 too.
    lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    y = _CODES if name == "LDA" else None
    kwargs = {"reg_cov": 0.0} if name == "LDA" else {}
    for X in (np.full((60, 3), 7.0), 1e-20 * _X):
        gpu.linalg.eigh(gpu.full((3, 3), gpu.inf, dtype))
        model = _fit(_build(f"decomp.{name}", **kwargs), X, y)
        _assert_finite(model)
        if X[0, 0] == 7:
            np.testing.assert_array_equal(_as_numpy(model.explained_variance_ratio_), 0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("dtype", "scale"), [("float64", 1e15), ("float32", 1e-20)])
@pytest.mark.parametrize("path", [*(c.path for c in _SCALED), "svm.LinearSVC", "svm.LinearSVR"])
def test_finite_state_in_other_units(lunar, request, path, dtype, scale, device):
    _use(lunar, request, device, dtype)
    case = next(c for c in (*_SCALED, *_DIVERGING) if c.path == path)
    _assert_finite(_fit(case.build(), scale * case.X, case.y))


@pytest.mark.parametrize("device", _DEVICES)
def test_large_finite_weight(lunar, request, device):
    _use(lunar, request, device)
    model = _fit(_build("linear.LinearRegression"), 1e-10 * _X[:, :1], 1e20 * _X[:, 0])
    np.testing.assert_allclose(_as_numpy(model.coef_), [1e30], rtol=1e-5)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_zero_variance_of_gaussian_nb(lunar, request, dtype, device):
    # The variance 0 is finite. Only the probabilities are NaN, as in scikit-learn (D-167).
    _use(lunar, request, device, dtype)
    one_sample = _fit(_build("naive_bayes.GaussianNB"), _X[:1], _CODES[:1])
    X = _X.copy()
    X[_CODES == 1, 2] = 7.0
    constant_feature = _fit(_build("naive_bayes.GaussianNB", eps=0.0), X, _CODES)
    for model, data in ((one_sample, _X[:1]), (constant_feature, X)):
        _assert_finite(model)
        assert (_as_numpy(model.var_) == 0).any()
        assert np.isnan(_as_numpy(model.predict_proba(data.tolist()))).any()
    # With the default eps the same feature gives no NaN.
    model = _fit(_build("naive_bayes.GaussianNB"), X, _CODES)
    assert np.isfinite(_as_numpy(model.predict_proba(X.tolist()))).all()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_zero_variance_of_gaussian_nb_for_many_constants(lunar, request, dtype, device):
    # The sum of n equal numbers divided by n often differs from the number by one rounding step,
    # depending on the number, on n and on the device. One data set can miss this, 300 cannot.
    _use(lunar, request, device, dtype)
    rng = np.random.default_rng(939)
    wrong = []
    for i in range(300):
        counts = rng.integers(2, 60, size=3)
        codes = rng.permutation(np.repeat([0, 1, 2], counts))
        X = 10 ** rng.uniform(-3, 3) * rng.normal(size=(len(codes), 3))
        X[codes == 1, 0] = X[0, 0]  # constant in one class
        X[:, 1] = X[:3, 1][codes]  # constant in every class
        model = _fit(_build("naive_bayes.GaussianNB", eps=0.0), X, codes)
        var = _as_numpy(model.var_)
        assert (var[[0, 2], 0] > 0).all() and (var[:, 2] > 0).all()
        constant = [var[1, 0], *var[:, 1]]
        if np.any(constant):
            wrong.append((i, counts.tolist(), constant))
    assert not wrong, f"{len(wrong)} of 300 data sets have a variance above 0, first: {wrong[0]}"


# ======================================================
# Checks and guards that only special data reach
# ======================================================
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_infinite_weights_of_lda_with_a_finite_covariance(lunar, request, device):
    # Equal samples in every class leave only reg_cov = 1e-6 in the covariance. The intercept
    # -0.5 * mean^2 / cov of the outer classes is near -1e34 / 1e-6, outside of float32.
    _use(lunar, request, device)
    model = _build("decomp.LDA")
    with pytest.raises(ValueError) as info:
        _fit(model, 1e17 * np.array([[-1.0], [-1], [0], [0], [1], [1]]), np.repeat([0, 1, 2], 2))
    _assert_message(str(info.value), model, ["intercept_"])
    assert model.coef_ is None


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_infinite_variance_of_a_finite_covariance(lunar, request, device):
    # Every entry of cov_ is 2e38. The only variance is their sum over the 8 equal features
    # divided by n_samples - 1 = 3, so 5.3e38.
    _use(lunar, request, device)
    model = _build("decomp.IncrementalPCA")
    model.partial_fit(np.eye(2, 8).tolist())
    before = _state(model)
    with pytest.raises(ValueError) as info:
        model.partial_fit([[1e19] * 8, [-1e19] * 8])
    _assert_message(str(info.value), model, ["explained_variance_"])
    after = _state(model)
    assert after.keys() == before.keys()
    for key, values in before.items():
        np.testing.assert_array_equal(after[key], values, err_msg=key)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("pairs", "ratings", "kwargs", "attribute"),
    [
        # Factors of 0 have no gradient. Every user has one error of +-1, so the step is 1e38. An
        # item has ten equal errors, so its step is 1e39.
        (
            np.stack([np.arange(20), np.arange(20) // 10], axis=1),
            np.repeat([1.0, -1.0], 10),
            {"lr": 1e38, "init_std": 0.0, "n_epochs": 1},
            "item_bias",
        ),
        # Without training only the mean of the ratings is computed.
        (_PAIRS, np.full(200, 3e38), {"n_epochs": 0}, "global_mean"),
    ],
    ids=["item_bias", "global_mean"],
)
def test_other_infinite_parts_of_biased_mf(
    lunar, request, pairs, ratings, kwargs, attribute, device
):
    _use(lunar, request, device)
    model = _build("recommender.BiasedMF", batch_size=200, **kwargs)
    with pytest.raises(ValueError) as info:
        _fit(model, pairs, ratings)
    _assert_message(str(info.value), model, [attribute])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_only_the_user_factors_are_infinite(lunar):
    # A single user has 40 ratings, and every item has one. The step of the user is the sum of 40
    # terms of the size 5 lr |q_i|, but the step of an item is one term 5 lr |p|.
    lunar.set_dtype("float32")
    pairs = np.stack([np.zeros(40, dtype=np.int64), np.arange(40)], axis=1)
    errors = 0
    for seed in range(20):
        lunar.set_seed(seed)
        model = _build(
            "recommender.MatrixFactorization",
            n_factors=1, lr=3e37, reg=0.0, init_std=0.5, n_epochs=1, batch_size=40,
        )
        try:
            _fit(model, pairs, np.full(40, 5.0))
        except ValueError as error:
            _assert_message(str(error), model, ["user_factors"])
            errors += 1
        else:
            _assert_finite(model)
    assert errors > 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
def test_failed_fit_keeps_the_number_of_steps(lunar, request, device):
    # The other tests run both fits with the same number of steps, so they cannot see this.
    _use(lunar, request, device)
    model = _fit(_build("linear.LogisticRegression", max_iter=3, tol=0), _X, _CODES)
    model.max_iter = 8
    with pytest.raises(ValueError, match="LogisticRegression"):
        _fit(model, 1e20 * _X, _CODES)
    assert model.n_iter_ == 3

    mixture = _fit(_build("cluster.GaussianMixture", n_components=3, tol=1.0), _X)
    assert mixture.converged_
    steps = mixture.n_iter_
    # The check before the first step cannot find an infinite reg_covar.
    mixture.reg_covar, mixture.max_iter = 1e39, steps + 1
    with pytest.raises(ValueError, match="GaussianMixture"):
        _fit(mixture, _X)
    assert mixture.converged_ and mixture.n_iter_ == steps


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nothing_to_explain_gives_no_warning(lunar, dtype):
    # Data without variance divide 0 by 0 unless the code avoids it.
    lunar.set_dtype(dtype)
    for name in ("PCA", "IncrementalPCA"):
        model = _fit(_build(f"decomp.{name}"), np.full((60, 3), 7.0))
        _assert_finite(model)
        np.testing.assert_array_equal(model.explained_variance_ratio_, 0)
        np.testing.assert_array_equal(model.explained_variance_, 0)
    for name in ("LassoRegression", "ElasticNetRegression"):
        model = _fit(_build(f"linear.{name}", alpha=0.01), _X, np.full(60, 7.0))
        np.testing.assert_array_equal(_as_numpy(model.coef_), 0)
        assert _as_numpy(model.intercept_) == 7


# ======================================================
# Wrong results with a finite state (F6.1a)
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gaussian_mixture_without_steps(lunar, request, dtype, device):
    # The model is the start from KMeans. No step has computed the bound, so it stays -inf.
    from scipy.stats import multivariate_normal
    from sklearn.mixture import GaussianMixture

    _use(lunar, request, device, dtype)
    X = _X + 20 * _CODES[:, None]  # every start of KMeans finds groups this far apart
    expected = GaussianMixture(3, max_iter=0, random_state=0).fit(X)
    assert (expected.lower_bound_, expected.n_iter_) == (-np.inf, 0)
    model = _fit(_build("cluster.GaussianMixture", n_components=3, max_iter=0), X)
    assert model.lower_bound_ == -np.inf
    assert model.n_iter_ == 0
    assert not model.converged_
    # The numbers of the components are arbitrary.
    order = np.argsort(_as_numpy(model.means_)[:, 0])
    expected_order = np.argsort(expected.means_[:, 0])
    # The first covariances differ: here they are the covariance of all data, and scikit-learn uses
    # one per group.
    assert np.isfinite(_as_numpy(model.covariances_)).all()
    for name in ("weights_", "means_"):
        actual = _as_numpy(getattr(model, name))[order]
        np.testing.assert_allclose(
            actual, getattr(expected, name)[expected_order], rtol=1e-4, atol=1e-5, err_msg=name
        )
    # Other covariances give other predictions, so the reference is argmax_k w_k N(x | mu_k, S_k).
    # The weights are equal.
    parameters = [_as_numpy(v).astype(np.float64) for v in (model.means_, model.covariances_)]
    densities = [multivariate_normal(*pair).logpdf(X) for pair in zip(*parameters, strict=True)]
    labels = _as_numpy(model.predict(X.tolist()))
    np.testing.assert_array_equal(labels, np.argmax(densities, axis=0))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
# LAPACK rejects an infinite matrix, while the GPU returns NaN.
@pytest.mark.parametrize("device", _DEVICES)
def test_infinite_scatter_between_classes_of_lda(lunar, request, device):
    # Constant classes leave only reg_cov = 1e-6 in the covariance. The squares of the whitened
    # means are near 2^120 / 1e-6 = 1e42, outside of float32.
    _use(lunar, request, device)
    model = _build("decomp.LDA")
    before = _state(_fit(model, _X, _CODES))
    corners = 2.0**60 * np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    with pytest.raises(ValueError) as info:
        _fit(model, np.repeat(corners, 3, axis=0), np.repeat(np.arange(4), 3))
    # LinAlgError is a subclass of ValueError, but it says nothing about the data.
    assert info.type is ValueError
    _assert_message(str(info.value), model, ["coef_", "intercept_", "Sb_tilde"])
    for key, values in _state(model).items():
        np.testing.assert_array_equal(values, before[key], err_msg=key)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale", [1e20, 1e30])
def test_infinite_scores_of_linear_svc(lunar, request, scale, device):
    # The weights are finite, about lr * scale, but X @ W is infinite or NaN. The comparison
    # NaN < 1 is False, so these samples would leave the gradient without any error.
    _use(lunar, request, device)
    model = _fit(_build("svm.LinearSVC", n_epochs=200), _X, _CODES)
    before = _state(model)
    with pytest.raises(ValueError) as info:
        _fit(model, scale * _X, _CODES)
    assert type(model).__name__ in str(info.value)
    assert re.search(r"(?i)scale", str(info.value))
    for key, values in _state(model).items():
        np.testing.assert_array_equal(values, before[key], err_msg=key)


@pytest.mark.parametrize("device", _DEVICES)
def test_large_finite_scores_of_linear_svc(lunar, request, device):
    X = 1e18 * _X
    expected = _fit(_build("svm.LinearSVC", n_epochs=200), X, _CODES)
    _use(lunar, request, device)
    model = _fit(_build("svm.LinearSVC", n_epochs=200), X, _CODES)
    coef = _as_numpy(expected.coef_)
    np.testing.assert_allclose(
        _as_numpy(model.coef_), coef, rtol=0, atol=1e-4 * np.abs(coef).max()
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fails_in", ["__init__", "step"])
def test_failing_optimizer_keeps_the_last_model(lunar, request, fails_in, device):
    from lunarlearn.nn.optim.optimizers import SGD

    class Broken(SGD):
        def __init__(self, lr):
            if fails_in == "__init__":
                raise TypeError("broken optimizer")
            super().__init__(lr)
            self.steps = 0

        def step(self, params):
            self.steps += 1
            if self.steps == 3:
                raise TypeError("broken optimizer")
            super().step(params)

    _use(lunar, request, device)
    model = _fit(_build("linear.LogisticRegression", max_iter=5, tol=0), _X, _CODES)
    before, probabilities = dict(vars(model)), _as_numpy(model.predict_proba(_X.tolist()))
    model.optim = Broken
    with pytest.raises(TypeError, match="broken optimizer"):
        _fit(model, 2 * _X[:, :2], _CODES % 2)
    for key in before.keys() - {"optim"}:
        assert vars(model)[key] is before[key], key
    np.testing.assert_array_equal(_as_numpy(model.predict_proba(_X.tolist())), probabilities)

    # An estimator without a model has nothing to come back to.
    model = _build("linear.LogisticRegression")
    model.optim = Broken
    with pytest.raises(TypeError, match="broken optimizer"):
        _fit(model, _X, _CODES)
    for method in _PROBABILITIES:
        with pytest.raises(RuntimeError, match="not fitted"):
            getattr(model, method)(_X.tolist())


# ======================================================
# All estimators
# ======================================================
def _public_estimators():
    from lunarlearn import ml
    from lunarlearn.ml.base import Estimator

    for package in ml.__all__:
        module = importlib.import_module(f"lunarlearn.ml.{package}")
        for name in module.__all__:
            value = getattr(module, name)
            if inspect.isclass(value) and issubclass(value, Estimator):
                yield f"{package}.{name}"


def test_every_estimator_has_a_case_or_a_reason():
    covered = {case.path for case in _CASES.values()}
    assert not covered & WITHOUT_CHECK.keys()
    assert covered | WITHOUT_CHECK.keys() == set(_public_estimators())


@pytest.mark.parametrize(
    "contract",
    # LabelEncoder takes int64 labels, which cannot be 1e20.
    [c for c in REGISTRY if c.estimator in WITHOUT_CHECK and c.name != "LabelEncoder"],
    ids=lambda contract: contract.name,
)
def test_estimators_without_a_check_stay_finite(lunar, contract):
    # Squares of these features are infinite in float32.
    lunar.set_dtype("float32")
    model = contract.fit((1e20 * contract.X).tolist(), contract.targets(np.ndarray.tolist))
    models = [model, *(getattr(model, "estimators_", None) or [])]
    for each in models:
        for name, values in _state(each).items():
            assert np.isfinite(values).all(), name
        for node in getattr(each, "_nodes", []):
            assert np.isfinite(node.value).all()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["StandardScaler", "MinMaxScaler", "Imputer", "KNNClassifier", "KNNRegressor"])
def test_large_representable_mean(lunar, request, device, name):
    from sklearn import impute, neighbors, preprocessing

    _use(lunar, request, device)
    # Quantize once so both implementations see the same inputs.
    X = np.column_stack([np.linspace(1e37, 3e37, 60), np.arange(60), np.full(60, 3e37)])
    X = X.astype("f4").astype("f8")
    if name.startswith("KNN"):
        classifier = name == "KNNClassifier"
        y = _CODES if classifier else _Y
        cls = neighbors.KNeighborsClassifier if classifier else neighbors.KNeighborsRegressor
        ref = cls(n_neighbors=1, algorithm="kd_tree").fit(X, y)
        model = _fit(_build("neighbors." + name, n_neighbors=1), X, y)
        np.testing.assert_allclose(_as_numpy(model.mean_), X.mean(axis=0), rtol=2e-6)
        np.testing.assert_allclose(_as_numpy(model.predict(X.tolist())), ref.predict(X), rtol=2e-6)
    else:
        if name == "Imputer":
            X[::4, 0] = np.nan
            ref, attrs = impute.SimpleImputer(), ["statistics_"]
        elif name == "StandardScaler":
            ref, attrs = preprocessing.StandardScaler(), ["mean_", "scale_"]
        else:
            ref, attrs = preprocessing.MinMaxScaler(), ["data_range_", "scale_"]
        ref.fit(X)
        model = _fit(_build("preprocessing." + name), X)
        for key in attrs:
            np.testing.assert_allclose(_as_numpy(getattr(model, key)), getattr(ref, key), rtol=2e-6)
    _assert_finite(model)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("n", [3, 127, 1000])
def test_means_at_the_end_of_the_range(lunar, request, device, n):
    from sklearn.preprocessing import StandardScaler

    _use(lunar, request, device)
    limit = float(np.finfo("f4").max)
    t = np.linspace(0, 1, n)
    X = np.column_stack([-limit * (0.8 + 0.2 * t), limit * (2 * t - 1), np.full(n, 3e38), t])
    X = X.astype("f4").astype("f8")
    ref = StandardScaler().fit(X)
    model = _fit(_build("preprocessing.StandardScaler"), X)
    # The mean of the second column is near 0, so compare with the size of the features.
    error = np.abs(_as_numpy(model.mean_).astype("f8") - ref.mean_) / np.abs(X).max(axis=0)
    assert error.max() < 2e-7
    np.testing.assert_allclose(_as_numpy(model.scale_), ref.scale_, rtol=2e-6)
    # Scaling by a power of two adds no rounding, so the mean of equal numbers is exact.
    assert _as_numpy(model.mean_)[2] == X[0, 2]
