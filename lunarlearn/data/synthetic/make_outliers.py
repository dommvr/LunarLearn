import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_options,
)


def make_outliers(
    n_samples=2000,
    n_features=2,
    outlier_ratio=0.05,          # fraction of points that are outliers
    inlier_std=1.0,
    outlier_mode="uniform",      # "uniform" or "far_gaussian"
    box_scale=8.0,               # for uniform: outliers in [-box_scale, box_scale]^d
    far_center_scale=8.0,        # for far_gaussian: center ~ N(0, far_center_scale^2)
    outlier_std=0.5,             # for far_gaussian
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Anomaly dataset: one main Gaussian cluster + a small set of outliers.
    Returns:
        X: (n_samples, n_features)
        y: (n_samples,) with 0=inlier, 1=outlier

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, n_features < 1,
            outlier_ratio outside [0, 1), or an unknown outlier_mode.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(inlier_std=inlier_std, outlier_std=outlier_std)
    _check_options("outlier_mode", [outlier_mode], ("uniform", "far_gaussian"))
    if outlier_ratio < 0 or outlier_ratio >= 1:
        raise ValueError("outlier_ratio must be in [0, 1)")
    if n_features < 1:
        raise ValueError("n_features must be >= 1")

    rng = _get_rng(random_state)

    n_out = int(round(float(outlier_ratio) * n_samples))
    n_in = n_samples - n_out

    # Inliers
    Xin = rng.normal(0.0, 1.0, size=(n_in, n_features)).astype(dtype)
    Xin = Xin * np.asarray(float(inlier_std), dtype=dtype)
    yin = np.zeros((n_in,), dtype=np.int64)

    # Outliers
    if n_out > 0:
        if outlier_mode == "uniform":
            lo = np.full((n_features,), -float(box_scale), dtype=dtype)
            hi = np.full((n_features,), float(box_scale), dtype=dtype)
            Xo = rng.uniform(0.0, 1.0, size=(n_out, n_features)).astype(dtype)
            Xo = lo + (hi - lo) * Xo
        else:
            # Place a far-away Gaussian cluster
            center = rng.normal(0.0, float(far_center_scale), size=(n_features,)).astype(dtype)
            Xo = rng.normal(0.0, 1.0, size=(n_out, n_features)).astype(dtype)
            Xo = Xo * np.asarray(float(outlier_std), dtype=dtype) + center

        yo = np.ones((n_out,), dtype=np.int64)

        X = np.concatenate([Xin, Xo], axis=0)
        y = np.concatenate([yin, yo], axis=0)
    else:
        X, y = Xin, yin

    if shuffle:
        perm = rng.permutation(X.shape[0])
        X = X[perm]
        y = y[perm]

    return _to_active_device((X.astype(dtype), y))
