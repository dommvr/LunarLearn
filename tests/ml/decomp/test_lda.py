"""LDA against LinearDiscriminantAnalysis from scikit-learn.

The solver "eigen" is the reference for ordinary data, and "svd" for data with directions that have
no variance within the classes. It ignores them, and "eigen" fails.

Both divide the covariance within the classes by n (D-139). reg_cov is 0 in the comparisons, because
scikit-learn has no such argument. The discriminant directions are unique up to the sign.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _build(**kwargs):
    from lunarlearn.ml.decomp import LDA

    return LDA(**{"reg_cov": 0.0, **kwargs})


def _fit(X, y, **kwargs):
    return _build(**kwargs).fit(tensor(X), tensor(y))


def _output(model, X, method="transform"):
    return np.array(_as_numpy(getattr(model, method)(tensor(X))))


def _reference(X, y, n_components=None):
    return LinearDiscriminantAnalysis(solver="eigen", n_components=n_components).fit(X, y)


def _projection(expected, X, new):
    """Return the projection minus that of the mean of X. The eigen solver does not center."""
    return expected.transform(new) - expected.transform(X).mean(axis=0)


def _assert_same_up_to_sign(actual, expected, *, atol):
    """Compare columns that may have reversed signs."""
    assert actual.shape == expected.shape
    signs = np.where((actual * expected).sum(axis=0) < 0, -1.0, 1.0)
    np.testing.assert_allclose(actual * signs, expected, rtol=0, atol=atol)


# ======================================================
# Data
# ======================================================
def _load(name):
    """Return X (n, d) and y. The names of random data say the number of classes K and d."""
    if name in ("iris", "wine"):
        return getattr(datasets, f"load_{name}")(return_X_y=True)
    n_classes, d = {"K2_d3": (2, 3), "K4_d1": (4, 1), "K5_d2": (5, 2), "K4_d3": (4, 3)}[name]
    rng = np.random.default_rng(1)
    codes = np.repeat(np.arange(n_classes), 10 + 7 * np.arange(n_classes))  # unequal classes
    means = 1.5 * rng.normal(size=(n_classes, d))
    X = means[codes] + rng.normal(size=(len(codes), d)) @ rng.normal(size=(d, d))
    return X, np.array([-3, 1, 2, 7, 11])[codes]


def _new_points(X):
    return X + 0.5 * X.std(axis=0) * np.random.default_rng(1).normal(size=X.shape)


_ALL = ["iris", "wine", "K2_d3", "K4_d1", "K5_d2", "K4_d3"]


# ======================================================
# Classifier
# ======================================================
@pytest.mark.parametrize("data", _ALL)
def test_class_statistics(lunar, data):
    X, y = _load(data)
    model, expected = _fit(X, y), _reference(X, y)
    np.testing.assert_array_equal(_as_numpy(model.classes_), expected.classes_)
    np.testing.assert_allclose(_as_numpy(model.priors_), expected.priors_, rtol=1e-12)
    np.testing.assert_allclose(_as_numpy(model.means_), expected.means_, rtol=0, atol=1e-10)
    np.testing.assert_allclose(_as_numpy(model.mean_), X.mean(axis=0), rtol=0, atol=1e-10)


@pytest.mark.parametrize("data", _ALL)
def test_classifier_matches_sklearn(lunar, data):
    X, y = _load(data)
    model, expected = _fit(X, y), _reference(X, y)
    np.testing.assert_allclose(
        _as_numpy(model.cov_), expected.covariance_, rtol=0, atol=1e-9 * expected.covariance_.max()
    )
    for values in (X, _new_points(X)):
        probabilities = expected.predict_proba(values)
        np.testing.assert_allclose(
            _output(model, values, "predict_proba"), probabilities, rtol=0, atol=1e-8
        )
        np.testing.assert_array_equal(_output(model, values, "predict"), expected.predict(values))
    # The same numbers added to the scores of all classes change no probability, so only the
    # differences between classes are unique. For two classes scikit-learn stores the difference.
    for name in ("coef_", "intercept_"):
        actual, reference = _as_numpy(getattr(model, name)), getattr(expected, name)
        if len(reference) > 1:
            reference = reference[1:] - reference[0]
        np.testing.assert_allclose(actual[1:] - actual[0], reference, rtol=1e-6, err_msg=name)


@pytest.mark.filterwarnings("ignore:Only one sample available")  # from scikit-learn
@pytest.mark.parametrize("sizes", [(1, 30, 30), (1, 1, 40)], ids=str)
def test_class_with_one_sample(lunar, sizes):
    # The sample is the mean of its class, so it adds nothing to the covariance, but it still
    # counts in n and in P(k).
    X, y = _load("iris")
    chosen = np.concatenate([np.flatnonzero(y == c)[:size] for c, size in enumerate(sizes)])
    X, y = X[chosen], y[chosen]
    model, expected = _fit(X, y), _reference(X, y)
    np.testing.assert_allclose(_as_numpy(model.cov_), expected.covariance_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        _output(model, _new_points(X), "predict_proba"),
        expected.predict_proba(_new_points(X)),
        rtol=0,
        atol=1e-8,
    )
    _assert_same_up_to_sign(_output(model, X), _projection(expected, X, X), atol=1e-7)


def test_one_class_is_rejected(lunar):
    X, y = _load("iris")
    assert_rejects(lambda: _fit(X, np.zeros_like(y)))
    with pytest.raises(ValueError, match="class"):
        _fit(X, np.zeros_like(y))


@pytest.mark.parametrize("options", [{}, {"reg_cov": 0.1}], ids=str)
def test_reg_cov_is_added_to_the_diagonal(lunar, options):
    from lunarlearn.ml.decomp import LDA

    X, y = _load("iris")
    X = np.concatenate([X, X[:, :1]], axis=1)  # a repeated feature makes the covariance singular
    centered = X - np.stack([X[y == c].mean(axis=0) for c in range(3)])[y]
    covariance = centered.T @ centered / len(X) + options.get("reg_cov", 1e-6) * np.eye(5)
    model = LDA(**options).fit(tensor(X), tensor(y))
    np.testing.assert_allclose(_as_numpy(model.cov_), covariance, rtol=0, atol=1e-10)
    np.testing.assert_allclose(_output(model, X, "predict_proba").sum(axis=1), 1, rtol=1e-12)
    assert (_output(model, X, "predict") == y).mean() > 0.95
    # Projected classes have the unit covariance: S.T @ (cov + reg I) @ S = I.
    scalings = _as_numpy(model.scalings_)
    np.testing.assert_allclose(scalings.T @ covariance @ scalings, np.eye(2), rtol=0, atol=1e-6)


# ======================================================
# Projection
# ======================================================
def _projection_cases():
    """Yield data, the argument n_components and the expected number of components."""
    for data, largest in (("iris", 2), ("wine", 2), ("K2_d3", 1), ("K4_d1", 1), ("K5_d2", 2)):
        for k in (None, *range(1, largest + 1)):
            yield data, k, k or largest
    yield "K4_d3", 2, 2


_CASES = list(_projection_cases())


@pytest.mark.parametrize(("data", "n_components", "k"), _CASES)
def test_projection_matches_sklearn(lunar, data, n_components, k):
    X, y = _load(data)
    model, expected = _fit(X, y, n_components=n_components), _reference(X, y, n_components)
    for values in (X, _new_points(X)):
        actual = _output(model, values)
        assert actual.shape == (len(X), k)
        _assert_same_up_to_sign(actual, _projection(expected, X, values), atol=1e-7)


@pytest.mark.parametrize(
    ("data", "n_components", "k"),
    _CASES,
)
def test_number_and_share_of_components(lunar, data, n_components, k):
    # The covariance between the classes has the rank min(K - 1, d).
    X, y = _load(data)
    model = _fit(X, y, n_components=n_components)
    assert model.n_components_ == k
    assert model.scalings_.shape == (X.shape[1], k)
    expected = _reference(X, y, n_components).explained_variance_ratio_
    assert expected.shape == (k,)
    np.testing.assert_allclose(_as_numpy(model.explained_variance_ratio_), expected, rtol=1e-8)


@pytest.mark.parametrize(
    ("data", "n_components"),
    [
        ("iris", 0),
        ("iris", -1),
        ("iris", 3),
        ("K2_d3", 2),
        ("K4_d1", 2),
        ("K5_d2", 3),
    ],
)
def test_wrong_n_components(lunar, data, n_components):
    X, y = _load(data)
    assert_rejects(lambda: _fit(X, y, n_components=n_components))
    with pytest.raises(ValueError, match="n_components"):
        _fit(X, y, n_components=n_components)


def test_fit_transform_uses_y(lunar):
    X, y = _load("iris")
    expected = _output(_fit(X, y), X)
    for result in (
        _build().fit_transform(tensor(X), tensor(y)),
        _build().fit_transform(tensor(X), y=tensor(y)),
    ):
        np.testing.assert_allclose(_as_numpy(result), expected, rtol=0, atol=1e-12)


# ======================================================
# Units, scales and directions without variance
# ======================================================
def _special(name):
    """Return X and y. A suffix adds features, or gives the unit after a star."""
    base, _, scale = name.partition(" * ")
    base, _, extra = base.partition(" + ")
    X, y = getattr(datasets, f"load_{base}")(return_X_y=True)
    added = {
        "": [],
        "repeated": [X[:, 0]],
        "constant": [np.full(len(X), 0.1)],
        "dependent": [X[:, 0] + X[:, 1], X[:, 2] - 2 * X[:, 3], X[:, :4].sum(axis=1)],
    }[extra]
    return np.column_stack([X, *added]) * float(scale or 1), y


def _assert_matches_svd_solver(lunar, data, device, dtype, points, atol, **options):
    """Compare probabilities, classes and the projection. points maps X to the tested data."""
    X, y = _special(data)
    if dtype == "float32":
        X = single_precision(X)
    expected = LinearDiscriminantAnalysis(solver="svd").fit(X, y)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    model = _fit(X, y, **options)
    for values in points(X):
        np.testing.assert_allclose(
            _output(model, values, "predict_proba"),
            expected.predict_proba(values),
            rtol=0,
            atol=atol,
        )
        np.testing.assert_array_equal(_output(model, values, "predict"), expected.predict(values))
        _assert_same_up_to_sign(_output(model, values), expected.transform(values), atol=atol)


@pytest.mark.parametrize(
    "data",
    [
        "iris",
        "iris * 1e-7",
        "iris * 1e5",
        "iris + repeated",
        "iris + constant",
        "iris + dependent",
        "wine",
        "wine + dependent",
        "breast_cancer",
    ],
)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("device", _DEVICES)
def test_matches_the_svd_solver(lunar, request, device, dtype, data):
    works = data in ("iris", "iris * 1e5") or (
        (data == "wine" and (device, dtype) != ("gpu", "float32"))
        or (data == "breast_cancer" and (device, dtype) == ("cpu", "float32"))
    )
    if not works:
        reason = "K-733" if data == "iris * 1e-7" else "K-734"
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))
    # The features of wine and breast_cancer have very different scales. Directions with a small
    # variance must stay, and only those with no variance are ignored.
    # The error is near eps * cond(R) * |z|, where R is the correlation within the classes and
    # |z| < 15. In float32 this is 1e-5 for iris and wine. The 30 features of breast_cancer are
    # strongly correlated, cond(R) is near 3e4, and it is 3e-2.
    atol = 1e-9 if dtype == "float64" else 3e-2 if data == "breast_cancer" else 1e-4
    _assert_matches_svd_solver(
        lunar, data, device, dtype, lambda X: (X, _new_points(X)), atol, reg_cov=0.0
    )


@pytest.mark.parametrize("data", ["iris + dependent", "wine + dependent"])
@pytest.mark.parametrize(
    "dtype",
    ["float64", pytest.param("float32", marks=pytest.mark.xfail(strict=True, reason="K-734"))],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_default_reg_cov_with_dependent_features(lunar, device, dtype, data):
    # 1e-6 is far below the variances, so for the training data it changes almost nothing.
    # New points off the plane of the features would differ, because reg_cov keeps that direction.
    _assert_matches_svd_solver(lunar, data, device, dtype, lambda X: (X,), 3e-4, reg_cov=1e-6)


@pytest.mark.xfail(strict=True, reason="K-734")
@pytest.mark.parametrize("device", _DEVICES)
def test_only_priors_without_variance_within_classes(lunar, device):
    # One sample per class: every direction is ignored, and nothing divides by zero.
    X = np.random.default_rng(0).normal(size=(3, 2))
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    model = _fit(X, np.arange(3))
    np.testing.assert_allclose(_output(model, X, "predict_proba"), 1 / 3, rtol=1e-12)
    np.testing.assert_array_equal(_output(model, X), np.zeros((3, 2)))


# ======================================================
# Float32 with a large offset
# ======================================================
_OFFSET = 1e4
_ULP = float(np.spacing(np.float32(_OFFSET)))  # 2**-10


def _shifted(samples, offset=_OFFSET):
    """Return X (samples, 3) with overlapping classes 0, 1 and 2, exact in float32."""
    rng = np.random.default_rng(4)
    y = np.arange(samples) % 3
    means = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 2.0, -1.0]])
    return single_precision(means[y] + rng.normal(size=(samples, 3)) + offset), y


def _use_float32(lunar, device):
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")


@pytest.mark.parametrize("samples", [2000, 60_000])
@pytest.mark.parametrize(
    "device",
    _DEVICES,
)
def test_float32_means_with_offset(lunar, device, samples):
    # The error of a float32 sum along axis 0 grows with the number of samples, see _column_mean.
    X, y = _shifted(samples)
    expected = _reference(X, y)
    _use_float32(lunar, device)
    model = _fit(X, y)
    for actual, mean in ((model.means_, expected.means_), (model.mean_, X.mean(axis=0))):
        actual = np.asarray(_as_numpy(actual), dtype=np.float64)
        np.testing.assert_allclose(actual, mean, rtol=0, atol=_ULP)


@pytest.mark.parametrize("samples", [2000, 60_000])
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_projection_with_offset(lunar, device, samples):
    X, y = _shifted(samples)
    expected = _reference(X, y)
    _use_float32(lunar, device)
    model = _fit(X, y)
    # The standard deviation within a class is 1, so the weights of a direction are at most about
    # 1. One ulp in every coordinate of the mean moves a projection by at most sqrt(3) ulp.
    _assert_same_up_to_sign(_output(model, X), _projection(expected, X, X), atol=2 * _ULP)


@pytest.mark.parametrize(
    "offset",
    [0.0, 1e3, 1e4],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_probabilities_with_offset(lunar, device, offset):
    # x @ w_c - mean_c @ w_c / 2 subtracts numbers near offset^2, i.e. 1e8 at 1e4, where the step
    # of float32 is 8. The difference between two classes is about 1 and decides about the class.
    X, y = _shifted(2000, offset)
    expected = _reference(X, y)
    probabilities = expected.predict_proba(X)
    _use_float32(lunar, device)
    model = _fit(X, y)
    assert model.predict_proba(tensor(X)).device == device
    # The rounded means move a score by about 2 ulp of the offset. Without an offset 3e-5 is left
    # for the other operations.
    atol = max(4 * float(np.spacing(np.float32(offset))), 3e-5)
    np.testing.assert_allclose(
        _output(model, X, "predict_proba"), probabilities, rtol=0, atol=atol
    )
    top = np.sort(probabilities, axis=1)
    clear = top[:, -1] - top[:, -2] > 2 * atol
    np.testing.assert_array_equal(_output(model, X, "predict")[clear], expected.predict(X)[clear])
