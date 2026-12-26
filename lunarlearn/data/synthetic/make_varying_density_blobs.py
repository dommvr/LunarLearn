import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _allocate_counts,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _normalize_weights,
)


def make_varying_density_blobs(
    n_samples=2000,
    centers=None,                 # array-like (n_clusters, n_features). If None, default 3 centers in 2D.
    cluster_stds=(0.2, 0.8, 1.6),  # per-cluster std (vary density)
    weights=None,                 # per-cluster sample weights, defaults uniform
    noise_ratio=0.0,              # fraction of extra uniform noise points
    noise_box=None,               # (low, high) or (low_vec, high_vec)
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Clustering stress-test: clusters with different variances (densities) and optional noise points.
    Returns:
        X: (n_samples + n_noise, n_features)
        y: (n_samples + n_noise,) where noise points have label -1

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative noise_ratio, or cluster_stds or
            weights of a wrong length or with a negative value.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)

    rng = _get_rng(random_state)

    # Default: 3 clusters in 2D with similar spacing
    if centers is None:
        centers = np.asarray([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]], dtype=dtype)
    else:
        centers = np.asarray(backend.to_device(centers, "cpu"), dtype=dtype)

    n_clusters = int(centers.shape[0])
    n_features = int(centers.shape[1])

    if len(cluster_stds) != n_clusters:
        raise ValueError(f"cluster_stds must have length {n_clusters}, got {len(cluster_stds)}")
    for std in cluster_stds:
        _check_deviations(cluster_stds=std)

    if weights is None:
        weights = [1.0 / n_clusters] * n_clusters
    else:
        weights = _normalize_weights(weights, n_clusters, name="weights")

    # Noise points count (additive)
    if noise_ratio < 0:
        raise ValueError("noise_ratio must be >= 0")
    n_noise = int(round(float(noise_ratio) * n_samples))

    # Main blob counts
    counts = _allocate_counts(n_samples, weights)

    X_parts = []
    y_parts = []

    for k in range(n_clusters):
        nk = counts[k]
        if nk <= 0:
            continue
        std = float(cluster_stds[k])
        Xk = rng.normal(0.0, 1.0, size=(nk, n_features)).astype(dtype)
        Xk = Xk * np.asarray(std, dtype=dtype) + centers[k]  # broadcast center
        X_parts.append(Xk)
        y_parts.append(np.full((nk,), k, dtype=np.int64))

    X = np.concatenate(X_parts, axis=0) if X_parts else np.empty((0, n_features), dtype=dtype)
    y = np.concatenate(y_parts, axis=0) if y_parts else np.empty((0,), dtype=np.int64)

    # Uniform noise points (label -1)
    if n_noise > 0:
        if noise_box is None:
            # Default noise box based on centers extent
            lo = np.min(centers, axis=0) - np.asarray(3.0, dtype=dtype)
            hi = np.max(centers, axis=0) + np.asarray(3.0, dtype=dtype)
        else:
            lo, hi = noise_box
            lo = np.asarray(backend.to_device(lo, "cpu"), dtype=dtype)
            hi = np.asarray(backend.to_device(hi, "cpu"), dtype=dtype)
            if lo.shape == ():
                lo = np.full((n_features,), lo, dtype=dtype)
            if hi.shape == ():
                hi = np.full((n_features,), hi, dtype=dtype)

        Xn = rng.uniform(0.0, 1.0, size=(n_noise, n_features)).astype(dtype)
        Xn = lo + (hi - lo) * Xn
        yn = np.full((n_noise,), -1, dtype=np.int64)

        X = np.concatenate([X, Xn], axis=0)
        y = np.concatenate([y, yn], axis=0)

    if shuffle:
        perm = rng.permutation(X.shape[0])
        X = X[perm]
        y = y[perm]

    return _to_active_device((X.astype(dtype), y))
