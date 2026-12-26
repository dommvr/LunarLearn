import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _sample_values,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_options,
)


def make_sparse_regression(
    n_samples=2000,
    n_features=30000,
    n_informative=100,
    density=0.001,
    noise=0.0,
    bias=0.0,
    distribution="lognormal",   # poisson/exponential/lognormal/normal
    nonnegative=False,          # allow signed features by default for regression
    tfidf_like=False,           # regression often prefers raw-ish features
    coef=False,                 # return true weights
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    High-dimensional sparse regression generator (dense matrix with many zeros).
    Returns:
        X: (n_samples, n_features)
        y: (n_samples,)
        (optional) w: (n_features,)
        informative_idx: indices of informative features

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, n_informative outside [1,
            n_features], a density outside (0, 1], or an unknown distribution.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(noise=noise)
    _check_options("distribution", [distribution], ("poisson", "exponential", "lognormal", "normal"))
    if n_features < 1:
        raise ValueError("n_features must be >= 1")
    if n_informative < 1 or n_informative > n_features:
        raise ValueError("n_informative must be in [1, n_features]")
    if density <= 0 or density > 1:
        raise ValueError("density must be in (0, 1]")

    rng = _get_rng(random_state)

    informative_idx = rng.choice(n_features, size=(n_informative,), replace=False).astype(np.int64)

    # sparse true coefficients
    w = np.zeros((n_features,), dtype=dtype)
    w_inf = rng.normal(0.0, 1.0, size=(n_informative,)).astype(dtype)
    w[informative_idx] = w_inf

    X = np.zeros((n_samples, n_features), dtype=dtype)

    mean_k = float(density) * float(n_features)

    for i in range(n_samples):
        k = int(rng.poisson(lam=max(mean_k, 1.0)))
        if k < 1:
            k = 1
        if k > n_features:
            k = n_features

        cols = rng.choice(n_features, size=(k,), replace=False).astype(np.int64)
        vals = _sample_values(rng, k, distribution, dtype, nonnegative=nonnegative)

        X[i, cols] = vals

    if tfidf_like:
        X = np.log1p(np.maximum(X, np.asarray(0, dtype=dtype)))
        denom = np.sqrt(np.sum(X * X, axis=1, keepdims=True)) + np.asarray(1e-12, dtype=dtype)
        X = X / denom

    y = X @ w + np.asarray(bias, dtype=dtype)

    if noise and noise > 0:
        y = y + rng.normal(0.0, noise, size=y.shape).astype(dtype)

    if shuffle:
        perm = rng.permutation(n_samples)
        X = X[perm]
        y = y[perm]

    if coef:
        return _to_active_device((X.astype(dtype), y.astype(dtype), w.astype(dtype), informative_idx))
    return _to_active_device((X.astype(dtype), y.astype(dtype), informative_idx))
