"""GaussianMixture against scikit-learn.

The density is p(x) = sum_j w_j N(x | mean_j, cov_j). For given parameters it is a formula, so it
agrees in float64. fit is EM from random centers, so the tests compare the mean log-likelihood.
"""

import numpy as np
import pytest
from sklearn import datasets, mixture
from sklearn.exceptions import ConvergenceWarning

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor


def _fit(X, n_components, seed=0, **kwargs):
    import lunarlearn.core as core
    from lunarlearn.ml.cluster import GaussianMixture

    core.set_seed(seed)
    return GaussianMixture(n_components=n_components, **kwargs).fit(tensor(X))


def _output(model, X, method="score_samples"):
    return np.asarray(_as_numpy(getattr(model, method)(tensor(X))), dtype=np.float64)


def _reference(weights, means, covariances):
    """Return a scikit-learn model with the given parameters."""
    weights, means, covariances = (
        np.asarray(_as_numpy(values), dtype=np.float64) for values in (weights, means, covariances)
    )
    model = mixture.GaussianMixture(n_components=len(weights))
    model.weights_, model.means_, model.covariances_ = weights, means, covariances
    # scikit-learn stores U with U @ U.T = inv(cov). For cov = L @ L.T this is inv(L).T.
    model.precisions_cholesky_ = np.linalg.inv(np.linalg.cholesky(covariances)).transpose(0, 2, 1)
    return model


def _with_parameters_of(model):
    return _reference(model.weights_, model.means_, model.covariances_)


def _blobs():
    """Return X (200, 2) with three distant clusters of different size and shape."""
    rng = np.random.default_rng(0)
    shapes = (
        (60, [[1.0, 0.5], [0.0, 0.5]], [0.0, 0.0]),
        (100, [[0.5, 0.0], [0.0, 1.5]], [8.0, 0.0]),
        (40, [[1.0, 0.0], [-0.6, 0.4]], [0.0, 9.0]),
    )
    return np.concatenate([rng.normal(size=(n, 2)) @ A + center for n, A, center in shapes])


def _load(name):
    return _blobs() if name == "blobs" else datasets.load_iris().data


# ======================================================
# Density for given parameters
# ======================================================
_WEIGHTS = np.array([0.2, 0.5, 0.3])
_MEANS = np.array([[0.0, 1.0], [3.0, -1.0], [-2.0, 0.5]])
_COVARIANCES = np.array(
    [[[1.0, 0.6], [0.6, 0.8]], [[0.5, 0.0], [0.0, 2.0]], [[0.3, -0.2], [-0.2, 0.4]]]
)


# The covariances already contain reg_covar, so it must not change the density again.
@pytest.mark.parametrize("reg_covar", [0.0, 1e-2])
def test_given_parameters_match_sklearn(lunar, reg_covar):
    model = _fit(_blobs(), 3, reg_covar=reg_covar)
    model.weights_, model.means_ = _WEIGHTS.copy(), _MEANS.copy()
    model.covariances_ = _COVARIANCES.copy()
    expected = _reference(_WEIGHTS, _MEANS, _COVARIANCES)
    # Far points have densities below exp(-745), which is 0 without logarithms.
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(size=(50, 2)) * 3, rng.normal(size=(10, 2)) * 60])
    assert expected.score_samples(X).min() < -745
    np.testing.assert_allclose(_output(model, X), expected.score_samples(X), rtol=1e-9)
    np.testing.assert_allclose(
        _output(model, X, "predict_proba"), expected.predict_proba(X), rtol=0, atol=1e-10
    )
    np.testing.assert_array_equal(_output(model, X, "predict"), expected.predict(X))


def test_density_uses_the_fitted_parameters(lunar):
    X = _load("iris")
    model = _fit(X, 2)
    expected = _with_parameters_of(model).score_samples(X)
    np.testing.assert_allclose(_output(model, X), expected, rtol=0, atol=1e-8)


_BAD_COVARIANCES = {
    "singular": [[1.0, 1.0], [1.0, 1.0]],
    "zero": [[0.0, 0.0], [0.0, 0.0]],
    "indefinite": [[1.0, 1.125], [1.125, 1.0]],  # eigenvalues 2.125 and -0.125
    "hopeless": [[1.0, 5.0], [5.0, 1.0]],  # eigenvalue -4, so reg_covar is not enough
}


@pytest.mark.parametrize("component", [0, 2])
@pytest.mark.parametrize("bad", _BAD_COVARIANCES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_only_a_bad_covariance_gets_more_regularization(lunar, device, bad, component):
    # NumPy raises LinAlgError for the whole stack. CuPy gives NaN or, for a singular matrix, a
    # finite factor with 0 on the diagonal.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    reg_covar = 0.25
    model = _fit(_blobs(), 3, reg_covar=reg_covar)
    covariances = _COVARIANCES.copy()
    covariances[component] = _BAD_COVARIANCES[bad]
    parameters = (_WEIGHTS, _MEANS, covariances)
    model.weights_, model.means_, model.covariances_ = (tensor(p).data for p in parameters)

    X = single_precision(3 * np.random.default_rng(1).normal(size=(50, 2)))
    if bad == "hopeless":
        # The density of this component counts as 0. The other weights stay as they are, so
        # they have the sum 1 - w. scikit-learn does not need the sum 1.
        kept = np.delete(np.arange(3), component)
    else:
        kept = np.arange(3)
        covariances[component] += reg_covar * np.eye(2)
    expected = _reference(_WEIGHTS[kept], _MEANS[kept], covariances[kept])
    probabilities = np.zeros((len(X), 3))
    probabilities[:, kept] = expected.predict_proba(X)
    rtol, atol = (1e-9, 1e-10) if device == "cpu" else (1e-5, 1e-5)
    np.testing.assert_allclose(_output(model, X), expected.score_samples(X), rtol=rtol)
    np.testing.assert_allclose(
        _output(model, X, "predict_proba"), probabilities, rtol=0, atol=atol
    )


@pytest.mark.parametrize("rows", [1, 7, 50, 199])
def test_blocks_do_not_change_the_result(lunar, monkeypatch, rows):
    # Real blocks have millions of elements, so no other test needs a second one. The last block
    # of the 200 samples is full only for 1 and 50 rows.
    from lunarlearn.ml.cluster import gaussian_mixture

    X, k = _blobs(), 3
    expected = _fit(X, k)
    monkeypatch.setattr(gaussian_mixture, "_BLOCK_SIZE", rows * k * X.shape[1])
    model = _fit(X, k)
    assert model.n_iter_ == expected.n_iter_
    for name in ("weights_", "means_", "covariances_"):
        actual = _as_numpy(getattr(model, name))
        np.testing.assert_allclose(actual, _as_numpy(getattr(expected, name)), rtol=0, atol=1e-9)
    np.testing.assert_allclose(_output(model, X), _output(expected, X), rtol=0, atol=1e-9)


# ======================================================
# EM
# ======================================================
@pytest.mark.parametrize(("data", "n_components"), [("iris", 2), ("iris", 3), ("blobs", 3)])
def test_likelihood_is_as_good_as_in_sklearn(lunar, data, n_components):
    X = _load(data)
    expected = mixture.GaussianMixture(n_components, n_init=10, random_state=0).fit(X).score(X)
    # Some starts end in a worse local maximum. There is no n_init, so take the best of three.
    scores = []
    for seed in range(3):
        model = _fit(X, n_components, seed=seed)
        assert _as_numpy(model.weights_).sum() == pytest.approx(1, abs=1e-12)
        assert model.converged_ and 1 < model.n_iter_ < model.max_iter
        scores.append(_with_parameters_of(model).score(X))
        # Both programs stop when a step gains less than tol = 1e-3.
        assert model.lower_bound_ == pytest.approx(scores[-1], abs=1e-3)
    assert max(scores) >= expected - 2e-3


def test_parameters_match_sklearn(lunar):
    # The clusters are distant, so both programs reach the same maximum with a small tol. As there
    # is no n_init, the best of three starts replaces it.
    X = _blobs()
    options = {"tol": 1e-12, "max_iter": 500}
    expected = mixture.GaussianMixture(3, n_init=10, random_state=0, **options).fit(X)
    models = [_fit(X, 3, seed=seed, **options) for seed in range(3)]
    model = max(models, key=lambda model: model.lower_bound_)
    ours, theirs = np.argsort(_as_numpy(model.weights_)), np.argsort(expected.weights_)
    for name in ("weights_", "means_", "covariances_"):
        actual = _as_numpy(getattr(model, name))[ours]
        np.testing.assert_allclose(actual, getattr(expected, name)[theirs], rtol=0, atol=2e-5)


def test_one_component_is_the_normal_distribution(lunar):
    X = _load("iris")
    model = _fit(X, 1, reg_covar=1e-3)
    np.testing.assert_allclose(_as_numpy(model.weights_), [1], rtol=1e-12)
    np.testing.assert_allclose(_as_numpy(model.means_), X.mean(axis=0)[None], rtol=1e-10)
    # Maximum likelihood divides by n. reg_covar is added once to the diagonal.
    covariance = np.cov(X.T, ddof=0) + 1e-3 * np.eye(4)
    np.testing.assert_allclose(_as_numpy(model.covariances_), covariance[None], rtol=1e-9)


def test_every_step_increases_the_likelihood(lunar):
    # The theorem holds for EM without regularization. The same seed gives the same start, so a
    # fit with one more step continues the previous one.
    X = _load("iris")
    scores = []
    for steps in range(1, 16):
        model = _fit(X, 3, max_iter=steps, tol=0.0, reg_covar=0.0)
        assert model.n_iter_ == steps and not model.converged_
        assert _as_numpy(model.weights_).sum() == pytest.approx(1, abs=1e-12)
        scores.append(_with_parameters_of(model).score(X))
    gains = np.diff(scores)
    assert gains.min() >= -1e-10
    assert gains[0] > 1e-2, "The first steps must change the model"


@pytest.mark.parametrize("steps", [1, 2, 5])
def test_one_step_matches_sklearn(lunar, steps):
    # scikit-learn makes one step from the parameters after `steps` steps. The covariances use the
    # new means. With the old ones EM still converges to the same model, only more slowly.
    X = _load("iris")
    options = {"tol": 0.0, "reg_covar": 0.0}
    before, after = (_fit(X, 3, max_iter=count, **options) for count in (steps, steps + 1))
    expected = mixture.GaussianMixture(
        3,
        max_iter=1,
        weights_init=_as_numpy(before.weights_),
        means_init=_as_numpy(before.means_),
        precisions_init=np.linalg.inv(_as_numpy(before.covariances_)),
        **options,
    )
    with pytest.warns(ConvergenceWarning):
        expected.fit(X)
    for name in ("weights_", "means_", "covariances_"):
        np.testing.assert_allclose(
            _as_numpy(getattr(after, name)), getattr(expected, name), rtol=0, atol=1e-9
        )


# ======================================================
# Regularization and arguments
# ======================================================
def _blob_and_equal_points():
    """Return X (90, 2). The last 30 points are equal: their covariance is 0."""
    return np.concatenate([_blobs()[:60], np.full((30, 2), 50.0)])


@pytest.mark.parametrize("reg_covar", [1e-6, 1e-2])
def test_equal_points_get_the_covariance_reg_covar(lunar, reg_covar):
    X = _blob_and_equal_points()
    model = _fit(X, 2, reg_covar=reg_covar)
    j = int(_as_numpy(model.means_)[:, 0].argmax())
    np.testing.assert_allclose(_as_numpy(model.means_)[j], [50, 50], rtol=1e-9)
    np.testing.assert_allclose(_as_numpy(model.weights_)[j], 1 / 3, rtol=1e-9)
    covariance = _as_numpy(model.covariances_)[j]
    np.testing.assert_allclose(covariance, reg_covar * np.eye(2), rtol=1e-6, atol=1e-12)
    assert np.isfinite(_output(model, X)).all()
    np.testing.assert_array_equal(_output(model, X, "predict") == j, np.arange(90) >= 60)


def test_density_of_equal_points(lunar):
    # log N(mean | mean, reg I) = -d/2 log(2 pi reg). Adding reg_covar once more would subtract
    # d/2 log 2 = 0.69.
    X = _blob_and_equal_points()
    expected = np.log(1 / 3) - np.log(2 * np.pi * 1e-6)
    np.testing.assert_allclose(_output(_fit(X, 2), X)[60:], expected, rtol=1e-6)


@pytest.mark.parametrize("n_components", [0, -1, 13])
def test_wrong_n_components(lunar, n_components):
    assert_rejects(lambda: _fit(_blobs()[:12], n_components))


# ======================================================
# Float32 and GPU
# ======================================================
@pytest.mark.parametrize(
    ("device", "offset", "data", "n_components"),
    [
        ("cpu", 0.0, "iris", 2),
        ("cpu", 0.0, "blobs", 3),
        ("cpu", 1e4, "iris", 2),
        ("cpu", 1e4, "blobs", 3),
        *(
            pytest.param("gpu", offset, *case, marks=pytest.mark.gpu)
            for offset in (0.0, 1e4)
            for case in (("iris", 2), ("blobs", 3))
        ),
    ],
)
def test_float32_likelihood(lunar, device, offset, data, n_components):
    # Rounding iris + 1e4 to float32 changes the likelihood itself, so the reference reads the
    # rounded data. Almost every start reaches the same maximum on this data, so one of the four
    # may fail. Bad first centers of KMeans fail more often.
    X = single_precision(_load(data) + offset)
    expected = mixture.GaussianMixture(n_components, n_init=5, random_state=0).fit(X).score(X)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    scores = []
    for seed in range(4):
        model = _fit(X, n_components, seed=seed)
        assert model.score_samples(tensor(X)).device == device
        scores.append(_output(model, X).mean())
        assert model.lower_bound_ == pytest.approx(scores[-1], abs=5e-3)
        assert _as_numpy(model.weights_).sum() == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(sorted(scores)[1:], expected, rtol=0, atol=5e-3)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)],
)
def test_float32_mean_of_many_samples(lunar, device):
    # The means are sums of the samples weighted by the responsibilities. Such a sum of numbers
    # near 1e4 loses digits in float32, unless the data are centered first.
    X = single_precision(np.random.default_rng(0).normal(size=(60_000, 2)) + 1e4)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    mean = np.asarray(_as_numpy(_fit(X, 1, max_iter=2).means_), dtype=np.float64)
    ulp = float(np.spacing(np.float32(1e4)))
    np.testing.assert_allclose(mean, X.mean(axis=0)[None], rtol=0, atol=ulp)
