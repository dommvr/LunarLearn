import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _flip_labels,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_fraction,
)


def make_xor(
    n_samples=1000,
    low=-1.0,
    high=1.0,
    feature_noise=0.0,
    flip_y=0.0,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    XOR dataset in 2D.
    Label rule: (x0 > 0) XOR (x1 > 0)
    Returns:
        X: (n_samples, 2), y: (n_samples,)

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, or flip_y outside [0, 1].
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(feature_noise=feature_noise)
    _check_fraction(flip_y=flip_y)

    rng = _get_rng(random_state)

    X = rng.uniform(low, high, size=(n_samples, 2)).astype(dtype)

    if feature_noise and feature_noise > 0:
        X = X + rng.normal(0.0, feature_noise, size=X.shape).astype(dtype)

    a = X[:, 0] > 0
    b = X[:, 1] > 0
    y = np.logical_xor(a, b).astype(np.int64)

    y = _flip_labels(y, n_classes=2, flip_y=flip_y, rng=rng)

    if shuffle:
        perm = rng.permutation(n_samples)
        X = X[perm]
        y = y[perm]

    return _to_active_device((X.astype(dtype), y))
