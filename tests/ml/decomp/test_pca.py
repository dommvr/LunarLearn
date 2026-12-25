"""PCA and IncrementalPCA against sklearn.decomposition.PCA.

The components are the eigenvectors of the covariance of X. They are unique up to the sign if the
eigenvalues are distinct. IncrementalPCA keeps the full covariance, so unlike the class of the same
name in scikit-learn it is exact, and PCA of all samples is its reference too.
"""

import numpy as np
import pytest
from sklearn import datasets, decomposition

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor

NAMES = ("PCA", "IncrementalPCA")
_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _build(name, n_components=None, **kwargs):
    from lunarlearn.ml import decomp

    return getattr(decomp, name)(n_components=n_components, **kwargs)


def _fit(name, X, n_components=None, **kwargs):
    return _build(name, n_components, **kwargs).fit(tensor(X))


def _partial_fit(batches, n_components=None):
    model = _build("IncrementalPCA", n_components)
    for batch in batches:
        assert model.partial_fit(tensor(batch)) is model
    return model


def _output(model, X, method="transform"):
    return np.asarray(_as_numpy(getattr(model, method)(tensor(X))), dtype=np.float64)


def _reference(X, n_components=None, **kwargs):
    return decomposition.PCA(n_components, svd_solver="full", **kwargs).fit(X)


# ======================================================
# Data
# ======================================================
def _data(name):
    """Return correlated features with distinct variances, or iris."""
    if name == "iris":
        return datasets.load_iris().data
    n, d = {"tall": (60, 5), "wide": (6, 9), "square": (5, 5)}[name]
    rng = np.random.default_rng(2)
    scales = 0.7 ** np.arange(d) * 3
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return rng.normal(size=(n, d)) * scales @ rotation + rng.normal(size=d) * 4


def _rank(X):
    """Centered data have the rank min(n - 1, d). The direction of a zero variance is arbitrary."""
    return min(len(X) - 1, X.shape[1])


# ======================================================
# Comparison
# ======================================================
def _signs(actual, expected):
    """Return the sign (k,) that turns every row of actual to the row of expected."""
    return np.where((actual * expected).sum(axis=1) < 0, -1.0, 1.0)


def _assert_attributes(model, X, k, *, atol=1e-10):
    """Compare all attributes with scikit-learn, the components up to the sign."""
    expected = _reference(X, k)
    r = min(k, _rank(X))
    assert model.n_components_ == k
    components = np.asarray(_as_numpy(model.components_), dtype=np.float64)
    assert components.shape == (k, X.shape[1])
    signs = _signs(components[:r], expected.components_[:r])
    np.testing.assert_allclose(
        signs[:, None] * components[:r], expected.components_[:r], rtol=0, atol=atol
    )
    np.testing.assert_allclose(components @ components.T, np.eye(k), rtol=0, atol=atol)
    np.testing.assert_allclose(_as_numpy(model.mean_), expected.mean_, rtol=0, atol=atol)
    for name in ("explained_variance_", "explained_variance_ratio_"):
        actual = _as_numpy(getattr(model, name))
        assert actual.shape == (k,)
        np.testing.assert_allclose(actual, getattr(expected, name), rtol=0, atol=atol, err_msg=name)
    # A zero variance has a rounding error near 1e-15, and its root is near 3e-8.
    np.testing.assert_allclose(
        _as_numpy(model.singular_values_)[:r], expected.singular_values_[:r], rtol=1e-8, atol=atol
    )


_SIZES = [
    (data, k)
    for data, largest in (("iris", 4), ("tall", 5), ("wide", 6), ("square", 5))
    for k in range(1, largest + 1)
]


# ======================================================
# Fit
# ======================================================
@pytest.mark.parametrize(("data", "k"), _SIZES)
@pytest.mark.parametrize("name", NAMES)
def test_attributes_match_sklearn(lunar, name, data, k):
    X = _data(data)
    _assert_attributes(_fit(name, X, k), X, k)


@pytest.mark.parametrize("data", ["tall", "wide", "square"])
@pytest.mark.parametrize("name", NAMES)
def test_default_keeps_all_components(lunar, name, data):
    X = _data(data)
    _assert_attributes(_fit(name, X), X, min(X.shape))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("data", ["iris", "tall", "wide"])
@pytest.mark.parametrize("device", _DEVICES)
def test_signs_match_sklearn(lunar, device, data, name):
    # -v is an eigenvector like v, so the result depends on the SVD routine. The rule from
    # scikit-learn removes this choice: the largest weight of a component is positive.
    X = _data(data)
    k = _rank(X)
    expected = _reference(X, k)
    largest = np.sort(np.abs(expected.components_), axis=1)
    assert (largest[:, -1] - largest[:, -2]).min() > 1e-3, "The largest weight is not unique"
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    model = _fit(name, X, k)
    np.testing.assert_allclose(_as_numpy(model.components_), expected.components_, atol=1e-9)
    np.testing.assert_allclose(_output(model, X), expected.transform(X), rtol=0, atol=1e-8)


@pytest.mark.parametrize("n_components", [0, -1, 6])
@pytest.mark.parametrize("name", NAMES)
def test_wrong_n_components(lunar, name, n_components):
    # The data have five features.
    X = _data("tall")
    assert_rejects(lambda: _fit(name, X, n_components))
    with pytest.raises(ValueError, match="n_components"):
        _fit(name, X, n_components)


def test_more_components_than_samples(lunar):
    # Only PCA, because IncrementalPCA can get more samples later.
    with pytest.raises(ValueError, match="n_components"):
        _fit("PCA", _data("wide"), 7)


# ======================================================
# Transform
# ======================================================
@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize(("data", "k"), [("iris", 1), ("iris", 4), ("tall", 3), ("wide", 5)])
def test_transform_matches_sklearn(lunar, data, k, whiten):
    X = _data(data)
    new = X + np.random.default_rng(1).normal(size=X.shape)
    model, expected = _fit("PCA", X, k, whiten=whiten), _reference(X, k, whiten=whiten)
    signs = _signs(_as_numpy(model.components_), expected.components_)
    codes = expected.transform(new)
    np.testing.assert_allclose(_output(model, new) * signs, codes, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        _output(model, codes * signs, "inverse_transform"),
        expected.inverse_transform(codes),
        rtol=0,
        atol=1e-8,
    )
    if whiten:
        # Whitened training data are uncorrelated and have the variance 1.
        covariance = np.atleast_2d(np.cov(_output(model, X).T))
        np.testing.assert_allclose(covariance, np.eye(k), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "scale",
    [pytest.param(1e-7, marks=pytest.mark.xfail(strict=True, reason="K-733")), 1.0, 1e5],
)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("device", _DEVICES)
def test_whitening_does_not_depend_on_the_unit(lunar, device, dtype, scale):
    # Whitened data have no unit, so iris in meters and in nanometers must give the same numbers.
    X = single_precision(_data("iris") * scale)
    expected = _reference(X, whiten=True)
    codes = expected.transform(X)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    model = _fit("PCA", X, whiten=True)
    signs = _signs(_as_numpy(model.components_), expected.components_)
    atol = {"float64": 1e-10, "float32": 3e-5}[dtype]
    np.testing.assert_allclose(_output(model, X) * signs, codes, rtol=0, atol=atol)
    restored = _output(model, codes * signs, "inverse_transform")
    np.testing.assert_allclose(restored / scale, X / scale, rtol=0, atol=atol)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("device", _DEVICES)
def test_whitening_of_constant_data(lunar, device, dtype):
    # All variances are 0, and 0 / 0 would be NaN.
    X = single_precision(np.tile([0.1, 1e4, -3.0], (9, 1)))
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    model = _fit("PCA", X, whiten=True)
    codes = _output(model, X)
    np.testing.assert_array_equal(codes, np.zeros((9, 3)))
    np.testing.assert_array_equal(_output(model, codes, "inverse_transform"), X)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_incremental_transform_matches_sklearn(lunar, k):
    X = _data("tall")
    new = X + np.random.default_rng(1).normal(size=X.shape)
    model, expected = _partial_fit(np.split(X, [7, 20]), k), _reference(X, k)
    signs = _signs(_as_numpy(model.components_), expected.components_)
    codes = expected.transform(new)
    np.testing.assert_allclose(_output(model, new) * signs, codes, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        _output(model, codes * signs, "inverse_transform"),
        expected.inverse_transform(codes),
        rtol=0,
        atol=1e-8,
    )


@pytest.mark.parametrize("name", NAMES)
def test_all_components_restore_the_data(lunar, name):
    X = _data("tall")
    model = _fit(name, X)
    restored = _output(model, _output(model, X), "inverse_transform")
    np.testing.assert_allclose(restored, X, rtol=0, atol=1e-10)


# ======================================================
# Batches
# ======================================================
@pytest.mark.parametrize("k", [None, 1, 3])
@pytest.mark.parametrize(
    "sizes", [(60,), (20, 20, 20), (7, 1, 30, 2, 20), (1, 1, 58), (59, 1), (2,) * 30], ids=str
)
def test_batches_match_all_samples(lunar, sizes, k):
    X = _data("tall")
    assert sum(sizes) == len(X)
    model = _partial_fit(np.split(X, np.cumsum(sizes)[:-1]), k)
    assert model.n_samples_seen_ == len(X)
    _assert_attributes(model, X, k or 5)


def test_every_batch_updates_the_model(lunar):
    # The batches have different means, so the shift of the mean is a large part of the variance.
    X = _data("tall") + np.repeat([[0.0], [5.0], [-9.0]], [10, 20, 30], axis=0)
    model = _build("IncrementalPCA", 2)
    for start, stop in ((0, 10), (10, 30), (30, 60)):
        model.partial_fit(tensor(X[start:stop]))
        _assert_attributes(model, X[:stop], 2)


def test_fit_starts_again_and_partial_fit_continues(lunar):
    X, other = _data("tall"), _data("wide")
    model = _partial_fit([other, other + 1])
    model.fit(tensor(X[:40]))  # with another number of features
    assert model.n_samples_seen_ == 40
    _assert_attributes(model, X[:40], 5)
    model.partial_fit(tensor(X[40:]))
    _assert_attributes(model, X, 5)


@pytest.mark.parametrize("columns", [1, 4, 6])
def test_first_batch_sets_the_number_of_features(lunar, columns):
    X = _data("tall")
    model = _partial_fit([X[:30]])
    assert_rejects(model.partial_fit, tensor(X[30:][:, np.arange(columns) % 5]))
    # The rejected batch leaves no trace.
    _assert_attributes(model.partial_fit(tensor(X[30:])), X, 5)


@pytest.mark.parametrize("is_first", [True, False])
def test_empty_batch_is_rejected(lunar, is_first):
    X = _data("tall")
    model = _build("IncrementalPCA") if is_first else _partial_fit([X[:30]])
    assert_rejects(model.partial_fit, tensor(X[:0]))
    _assert_attributes(model.partial_fit(tensor(X[30:])), X[30:] if is_first else X, 5)


@pytest.mark.gpu
def test_batch_on_another_device_is_rejected(lunar):
    X = _data("tall")
    model = _partial_fit([X[:30]])
    lunar.use_gpu(warmup=False)
    with pytest.raises(RuntimeError, match="use_cpu"):
        # A NumPy array goes to the active device, so only the model is on the wrong one.
        model.partial_fit(X[30:])
    lunar.use_cpu()
    _assert_attributes(model.partial_fit(tensor(X[30:])), X, 5)  # nothing changed


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
@pytest.mark.parametrize("start", ["partial_fit", "fit", "fit_again"])
def test_one_sample_is_not_enough(lunar, start, method):
    # The variance divides by n - 1 = 0. "Not fitted" would be a wrong hint.
    X = _data("tall")
    model = _build("IncrementalPCA")
    if start == "fit_again":
        model.fit(tensor(X))  # its components must not survive the next fit
    getattr(model, "partial_fit" if start == "partial_fit" else "fit")(tensor(X[:1]))
    with pytest.raises(RuntimeError, match="(?i)sample"):
        getattr(model, method)(tensor(X))
    _assert_attributes(model.partial_fit(tensor(X[1:])), X, 5)


@pytest.mark.xfail(strict=True, reason="K-736")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("device", _DEVICES)
def test_variances_are_never_negative(lunar, device, dtype):
    # Seven features, but only four independent ones. The three zero eigenvalues of the
    # covariance are computed as small numbers of any sign.
    iris = _data("iris")
    X = np.column_stack(
        [iris, iris[:, 0] + iris[:, 1], iris[:, 2] - 2 * iris[:, 3], iris.sum(axis=1)]
    )
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    model = _partial_fit(np.split(X, [40, 90]))
    expected = _reference(X)
    atol = 1e-5 if dtype == "float32" else 1e-12
    for name in ("explained_variance_", "explained_variance_ratio_"):
        actual = _as_numpy(getattr(model, name))
        assert (actual >= 0).all(), name
        np.testing.assert_allclose(actual, getattr(expected, name), rtol=0, atol=atol)


# ======================================================
# Float32 with a large offset
# ======================================================
_OFFSET = 1e4
_ULP = float(np.spacing(np.float32(_OFFSET)))  # 2**-10


@pytest.mark.parametrize(
    ("device", "samples", "fit"),
    [
        *(
            ("cpu", samples, fit)
            for samples in (2000, 40_000)
            for fit in ("PCA", "IncrementalPCA", "batches")
        ),
        pytest.param("gpu", 2000, "PCA", marks=pytest.mark.gpu),
        pytest.param("gpu", 40_000, "PCA", marks=pytest.mark.gpu),
        pytest.param("gpu", 2000, "batches", marks=pytest.mark.gpu),
        # n * mean is near 1e8, so updating the mean from it loses digits also on the GPU.
        pytest.param("gpu", 40_000, "batches", marks=pytest.mark.gpu),
    ],
)
def test_float32_with_offset(lunar, device, samples, fit):
    # The error of a float32 sum along axis 0 grows with the number of samples, see _column_mean.
    rng = np.random.default_rng(5)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    X = single_precision(rng.normal(size=(samples, 3)) * [4.0, 2.0, 1.0] @ rotation + _OFFSET)
    expected = _reference(X)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    if fit == "batches":
        model = _partial_fit(np.split(X, [samples // 5, samples // 2]))
    else:
        model = _fit(fit, X)
    assert model.transform(tensor(X[:5])).device == device
    mean = np.asarray(_as_numpy(model.mean_), dtype=np.float64)
    np.testing.assert_allclose(mean, X.mean(axis=0), rtol=0, atol=_ULP)
    np.testing.assert_allclose(
        _as_numpy(model.explained_variance_), expected.explained_variance_, rtol=1e-4
    )
    components = _as_numpy(model.components_)
    signs = _signs(components, expected.components_)
    np.testing.assert_allclose(
        signs[:, None] * components, expected.components_, rtol=0, atol=1e-4
    )
    # An error of one ulp in every coordinate of the mean moves a projection by at most
    # sqrt(3) ulp. Components are accurate to 1e-5, and the samples are up to 20 from the mean.
    error = np.abs(_output(model, X) * signs - expected.transform(X)).max()
    assert error < 2 * _ULP


@pytest.mark.parametrize("device", _DEVICES)
def test_float32_mean_of_many_batches(lunar, device):
    # Every batch updates the mean, so a small error in one update adds up. An update from the sum
    # n * mean, which is near 1e8 here, is several times less accurate.
    X = single_precision(np.random.default_rng(3).normal(size=(12_000, 3)) + _OFFSET)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _partial_fit(np.split(X, 120), 2)
    mean = np.asarray(_as_numpy(model.mean_), dtype=np.float64)
    np.testing.assert_allclose(mean, X.mean(axis=0), rtol=0, atol=_ULP)


@pytest.mark.xfail(strict=True, reason="K-735")
@pytest.mark.parametrize(
    ("device", "samples"), [("cpu", 12_000), pytest.param("gpu", 1200, marks=pytest.mark.gpu)]
)
def test_float32_small_batches_with_a_moving_mean(lunar, device, samples):
    # The data move by 3 during training. A late batch of 4 samples moves the mean by less than
    # half an ulp of 1e4, and such a step disappears when it is added to the mean itself.
    noise = np.random.default_rng(3).normal(size=(samples, 3))
    X = single_precision(noise + _OFFSET + np.linspace(0, 3, samples)[:, None])
    expected = _reference(X)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _partial_fit(np.split(X, samples // 4))
    mean = np.asarray(_as_numpy(model.mean_), dtype=np.float64)
    np.testing.assert_allclose(mean, X.mean(axis=0), rtol=0, atol=_ULP)
    np.testing.assert_allclose(
        _as_numpy(model.explained_variance_), expected.explained_variance_, rtol=1e-5
    )
