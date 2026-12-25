"""Naive Bayes against scikit-learn: P(k | x) is proportional to P(k) prod_j P(x_j | k).

The models are formulas without iterations, so attributes and probabilities agree in float64.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn import naive_bayes as sk

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor

NAMES = ("GaussianNB", "BernoulliNB", "MultinomialNB")
# BernoulliNB and MultinomialNB add eps <= 1e-9 to the shares of the classes. The smallest share
# here is 1/101, so the probabilities change by at most about 1e-7.
_ATOL = 2e-7


def _fit(name, X, y, **kwargs):
    from lunarlearn.ml import naive_bayes

    return getattr(naive_bayes, name)(**kwargs).fit(tensor(X), tensor(y))


def _output(model, X, method="predict_proba"):
    return np.array(_as_numpy(getattr(model, method)(tensor(X))))


def _assert_same(model, expected, X, *, atol=_ATOL):
    """Compare probabilities and predicted labels. Equal probabilities would make labels random."""
    probabilities = expected.predict_proba(X)
    top = np.sort(probabilities, axis=1)
    assert (top[:, -1] - top[:, -2] > 2 * atol).all(), "The reference has a tie"
    np.testing.assert_allclose(_output(model, X), probabilities, rtol=0, atol=atol)
    np.testing.assert_array_equal(_output(model, X, "predict"), expected.predict(X))
    np.testing.assert_array_equal(_as_numpy(model.classes_), expected.classes_)


# ======================================================
# Data
# ======================================================
def _load(name):
    """Return X and y. Class 2 of "rare" has two samples and that of "single" has one."""
    if name == "wine":
        return datasets.load_wine(return_X_y=True)  # variances from 0.01 to 1e5
    X, y = datasets.load_iris(return_X_y=True)
    n = {"iris": 150, "rare": 102, "single": 101}[name]
    return X[:n], y[:n]


def _counts():
    """Return counts (150, 6), like words in documents, with overlapping classes -2, 3 and 7."""
    rng = np.random.default_rng(0)
    codes = np.repeat([0, 1, 2], [90, 55, 5])
    rates = np.array(
        [
            [2.0, 1.0, 0.5, 3.0, 0.2, 1.0],
            [1.0, 2.0, 0.5, 2.0, 0.6, 1.5],
            [1.0, 1.0, 2.0, 2.0, 0.5, 0.2],
        ]
    )
    return rng.poisson(rates[codes]).astype(np.float64), np.array([-2, 3, 7])[codes]


# ======================================================
# GaussianNB
# ======================================================
# var = variance / n of the class + eps * (largest variance of a feature), like var_smoothing.
@pytest.mark.parametrize(
    ("data", "eps"),
    [
        ("iris", 0.0),
        ("wine", 0.0),
        ("rare", 0.0),
        ("iris", 1e-9),
        ("wine", 1e-9),
        ("rare", 1e-9),
        # The variance of one sample is 0, so only the smoothing is left.
        ("single", 1e-9),
        # A large value shows that eps changes only the variances and not the shares P(k).
        ("iris", 1e-2),
        ("wine", 1e-2),
    ],
)
def test_gaussian_matches_sklearn(lunar, data, eps):
    X, y = _load(data)
    expected = sk.GaussianNB(var_smoothing=eps).fit(X, y)
    model = _fit("GaussianNB", X, y, eps=eps)
    np.testing.assert_allclose(_as_numpy(model.theta_), expected.theta_, rtol=1e-12)
    np.testing.assert_allclose(_as_numpy(model.var_), expected.var_, rtol=1e-9)
    np.testing.assert_allclose(_as_numpy(model.class_prior_), expected.class_prior_, rtol=1e-12)
    points = np.concatenate([X, X + X.std(axis=0) * np.random.default_rng(1).normal(size=X.shape)])
    _assert_same(model, expected, points, atol=1e-9)


def test_gaussian_default_eps(lunar):
    from lunarlearn.ml.naive_bayes import GaussianNB

    assert GaussianNB().eps == sk.GaussianNB().var_smoothing == 1e-9


@pytest.mark.parametrize("offset", [0.0, 1e3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_gaussian_in_float32(lunar, device, offset):
    # mean(x^2) - mean(x)^2 of numbers near 1000 subtracts two numbers near 1e6, where the step of
    # float32 is 0.06. The variances are 0.01 to 3, so they need centered data.
    X, y = _load("iris")
    X = single_precision(X + offset)
    expected = sk.GaussianNB().fit(X, y)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit("GaussianNB", X, y)
    # A mean near 1000 has a rounding error up to d = 3e-5. The log-likelihood then changes by
    # d |x - mean| / var, which is about 3e-5 * 1 / 0.04 = 8e-4 between the two close classes, and
    # a probability by at most 1/4 of this per feature and class.
    atol = 1e-4 if offset == 0 else 5e-4
    assert model.predict_proba(tensor(X)).device == device
    np.testing.assert_allclose(_output(model, X), expected.predict_proba(X), rtol=0, atol=atol)
    np.testing.assert_allclose(_as_numpy(model.var_), expected.var_, rtol=1e-3)


# ======================================================
# BernoulliNB
# ======================================================
@pytest.mark.parametrize("alpha", [1.0, 0.1, 1e-3, 10.0])
@pytest.mark.parametrize("binarize", [0.0, 1.0, None])
def test_bernoulli_matches_sklearn(lunar, binarize, alpha):
    X, y = _counts()  # many values are equal to the threshold, and they must give 0
    if binarize is None:
        X = (X > 0).astype(np.float64)
    expected = sk.BernoulliNB(alpha=alpha, binarize=binarize).fit(X, y)
    model = _fit("BernoulliNB", X, y, alpha=alpha, binarize=binarize)
    np.testing.assert_allclose(
        _as_numpy(model.feature_log_prob_), expected.feature_log_prob_, atol=1e-6
    )
    np.testing.assert_allclose(
        _as_numpy(model.class_log_prior_), expected.class_log_prior_, atol=_ATOL
    )
    _assert_same(model, expected, np.unique(X, axis=0))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bernoulli_without_smoothing_is_finite(lunar, dtype):
    # Feature 0 is always 1 in class 1 and never in class 0, so without a limit log(0) appears.
    # The limits differ (eps here, alpha >= 1e-10 in scikit-learn), but both decide in the same way.
    lunar.set_dtype(dtype)
    X = np.array([[0, 0], [0, 1], [0, 1], [1, 0], [1, 1], [1, 0]], dtype=np.float64)
    y = np.array([0, 0, 0, 1, 1, 1])
    probabilities = _output(_fit("BernoulliNB", X, y, alpha=0.0), X)
    np.testing.assert_allclose(probabilities, y[:, None] == [0, 1], rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bernoulli_rare_zeros(lunar, dtype):
    # All 50 samples of class 1 have the feature, so 1 - p = alpha / (50 + 2 alpha) = 2e-5. The
    # difference 1 - p keeps only two or three digits of it in float32.
    lunar.set_dtype(dtype)
    X, y = np.repeat([0.0, 1.0], 50)[:, None], np.repeat([0, 1], 50)
    model = _fit("BernoulliNB", X, y, alpha=1e-3)
    expected = np.log(np.array([[50 + 1e-3], [1e-3]]) / (50 + 2e-3))
    np.testing.assert_allclose(
        _as_numpy(model.feature_log_neg_prob_), expected, rtol=1e-6, atol=1e-7
    )


@pytest.mark.parametrize("wrong", [-0.5, 1.5])
@pytest.mark.parametrize("method", ["fit", "predict", "predict_proba"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_bernoulli_without_threshold_needs_unit_range(lunar, device, method, wrong):
    # n_k - sum(x) counts the zeros of a class only for features in [0, 1]. Outside it can be
    # negative, and its logarithm is NaN.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    # Fractions are allowed, and the ends 0 and 1 too. scikit-learn has the same formulas.
    rng = np.random.default_rng(0)
    X, y = single_precision(rng.uniform(size=(30, 3))), np.repeat([-1, 4], [12, 18])
    X[0], X[1] = 0, 1
    expected = sk.BernoulliNB(binarize=None).fit(X, y)
    model = _fit("BernoulliNB", X, y, binarize=None)
    atol = 1e-5 if device == "gpu" else _ATOL
    np.testing.assert_allclose(_output(model, X), expected.predict_proba(X), rtol=0, atol=atol)

    X[3, 2] = wrong
    if method == "fit":
        call, args = _fit, ("BernoulliNB", X, y)
        kwargs = {"binarize": None}
    else:
        call, args, kwargs = getattr(model, method), (tensor(X),), {}
    with pytest.raises(ValueError, match="binarize"):
        call(*args, **kwargs)
    _fit("BernoulliNB", X, y).predict(tensor(X))  # with a threshold every number is allowed


# ======================================================
# MultinomialNB
# ======================================================
@pytest.mark.parametrize("alpha", [1.0, 0.1, 1e-3, 10.0])
def test_multinomial_matches_sklearn(lunar, alpha):
    X, y = _counts()
    expected = sk.MultinomialNB(alpha=alpha).fit(X, y)
    model = _fit("MultinomialNB", X, y, alpha=alpha)
    np.testing.assert_allclose(
        _as_numpy(model.feature_log_prob_), expected.feature_log_prob_, rtol=1e-10
    )
    np.testing.assert_allclose(
        _as_numpy(model.class_log_prior_), expected.class_log_prior_, atol=_ATOL
    )
    # Fractions are allowed too, e.g. tf-idf.
    _assert_same(model, expected, np.concatenate([np.unique(X, axis=0), X[::3] / 3]))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_multinomial_without_smoothing(lunar, dtype):
    # Feature 0 never occurs in class 0, so its probability is 0 and 0 * log(0) = NaN. Like
    # scikit-learn with force_alpha=False, alpha is at least 1e-10.
    lunar.set_dtype(dtype)
    X = np.array([[0, 2, 1], [0, 1, 1], [3, 1, 0], [1, 1, 2]], dtype=np.float64)
    y = np.array([0, 0, 1, 1])
    with pytest.warns(UserWarning, match="alpha too small"):
        expected = sk.MultinomialNB(alpha=0.0, force_alpha=False).fit(X, y)
    model = _fit("MultinomialNB", X, y, alpha=0.0)
    np.testing.assert_allclose(
        _as_numpy(model.feature_log_prob_), expected.feature_log_prob_, rtol=1e-5
    )
    np.testing.assert_allclose(_output(model, X), expected.predict_proba(X), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "gpu", marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="K-776")]
        ),
    ],
)
@pytest.mark.parametrize("scale", [1e28, 1e30])
def test_multinomial_probability_below_float32(lunar, scale, device):
    # Feature 0 is absent in class 0, so p = 1e-10 / 1e30 = 1e-40. This is not a normal number in
    # float32, and on the GPU it is 0, but log(p) = -92.
    X = scale * np.array([[0, 2, 1], [0, 1, 1], [3, 1, 0], [1, 1, 2]], dtype=np.float64)
    y = np.array([0, 0, 1, 1])
    with pytest.warns(UserWarning, match="alpha too small"):
        expected = sk.MultinomialNB(alpha=0.0, force_alpha=False).fit(X, y)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit("MultinomialNB", X, y, alpha=0.0)
    np.testing.assert_allclose(
        _as_numpy(model.feature_log_prob_), expected.feature_log_prob_, rtol=1e-5
    )


@pytest.mark.parametrize("method", ["fit", "predict", "predict_proba"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_multinomial_rejects_negative_features(lunar, device, method):
    # Negative counts have no meaning, and log of a negative probability is NaN.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    X, y = _counts()
    wrong = X.copy()
    wrong[3, 2] = -1
    if method == "fit":
        call, args = _fit, ("MultinomialNB", wrong, y)
    else:
        call, args = getattr(_fit("MultinomialNB", X, y), method), (tensor(wrong),)
    assert_rejects(call, *args)
    with pytest.raises(ValueError, match="(?i)negative"):
        call(*args)


# ======================================================
# All classes
# ======================================================
@pytest.mark.parametrize("name", NAMES)
def test_one_class_is_certain(lunar, name):
    # Naive Bayes accepts one class (D-156).
    X, _ = _counts()
    model = _fit(name, X, np.full(len(X), 4))
    np.testing.assert_array_equal(_as_numpy(model.classes_), [4])
    np.testing.assert_allclose(_output(model, X[:5]), np.ones((5, 1)))
    np.testing.assert_array_equal(_output(model, X[:5], "predict"), [4] * 5)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB"])
def test_gpu_matches_sklearn(lunar, gpu, name):
    X, y = _counts()
    expected = getattr(sk, name)().fit(X, y)
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit(name, X, y)
    assert model.predict_proba(tensor(X)).device == "gpu"
    _assert_same(model, expected, X, atol=1e-5)
