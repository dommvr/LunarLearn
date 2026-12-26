from numbers import Integral

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _allocate_counts,
    _normalize_weights,
    _to_active_device,
    _check_counts,
    _check_fraction,
)


def make_classification(
    n_samples=100,
    n_features=20,
    n_informative=2,
    n_redundant=2,
    n_repeated=0,
    class_weights=None,
    n_classes=2,
    n_clusters_per_class=2,
    class_sep=1.0,
    flip_y=0.01,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Cluster-based synthetic classification data, inspired by sklearn.make_classification.
    n_features must be a positive integer. The informative, redundant and repeated counts
    must be nonnegative integers whose sum is at most n_features. Any remaining features
    are noise. Repetition requires at least one informative or redundant feature.

    Returns:
        X: (n_samples, n_features) float array
        y: (n_samples,) int array (0..n_classes-1)

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, features, classes or clusters, class_weights of a
            wrong length or with a negative weight, or flip_y outside [0, 1].
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_fraction(flip_y=flip_y)

    for name, count, minimum in (
        ("n_features", n_features, 1),
        ("n_informative", n_informative, 0),
        ("n_redundant", n_redundant, 0),
        ("n_repeated", n_repeated, 0),
    ):
        if not isinstance(count, Integral) or isinstance(count, bool) or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {count}")
    if int(n_informative) + int(n_redundant) + int(n_repeated) > n_features:
        raise ValueError("n_informative + n_redundant + n_repeated must be <= n_features")
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    if n_clusters_per_class < 1:
        raise ValueError("n_clusters_per_class must be >= 1")

    rng = _get_rng(random_state)

    # class weights default: uniform
    weights = _normalize_weights(class_weights, n_classes)
    if weights is None:
        weights = [1.0 / n_classes] * n_classes
    class_counts = _allocate_counts(n_samples, weights)

    # Build informative features from Gaussian clusters
    X_inf_list = []
    y_list = []

    for c in range(n_classes):
        n_c = class_counts[c]
        if n_c == 0:
            continue

        # allocate across clusters
        cluster_counts = [n_c // n_clusters_per_class] * n_clusters_per_class
        for i in range(n_c % n_clusters_per_class):
            cluster_counts[i] += 1

        # Each class has its own "center", clusters are offsets around it
        class_center = rng.normal(loc=0.0, scale=class_sep, size=(n_informative,)).astype(dtype)

        for k, nk in enumerate(cluster_counts):
            if nk == 0:
                continue
            cluster_offset = rng.normal(loc=0.0, scale=0.5 * class_sep, size=(n_informative,)).astype(dtype)
            mean = class_center + cluster_offset
            Xk = rng.normal(loc=0.0, scale=1.0, size=(nk, n_informative)).astype(dtype)
            Xk = Xk + mean  # broadcast
            X_inf_list.append(Xk)
            y_list.append(np.full((nk,), c, dtype=np.int64))

    X_inf = np.concatenate(X_inf_list, axis=0) if X_inf_list else np.empty((0, n_informative), dtype=dtype)
    y = np.concatenate(y_list, axis=0) if y_list else np.empty((0,), dtype=np.int64)

    # Redundant features: linear combos of informative
    X_parts = [X_inf]
    if n_redundant > 0:
        A = rng.normal(loc=0.0, scale=1.0, size=(n_informative, n_redundant)).astype(dtype)
        X_red = X_inf @ A
        X_parts.append(X_red)

    # Repeated features: duplicates of existing features
    if n_repeated > 0:
        base = np.concatenate(X_parts, axis=1)
        if base.shape[1] == 0:
            raise ValueError("Cannot create repeated features with zero base features")
        idx = rng.randint(0, base.shape[1], size=(n_repeated,))
        X_rep = base[:, idx]
        X_parts.append(X_rep)

    X = np.concatenate(X_parts, axis=1) if len(X_parts) > 1 else X_parts[0]

    # Fill remaining noise features
    n_current = X.shape[1]
    n_noise = n_features - n_current
    if n_noise > 0:
        X_noise = rng.normal(loc=0.0, scale=1.0, size=(X.shape[0], n_noise)).astype(dtype)
        X = np.concatenate([X, X_noise], axis=1)

    # Shuffle samples and features if requested
    if shuffle:
        perm = rng.permutation(X.shape[0])
        X = X[perm]
        y = y[perm]

        feat_perm = rng.permutation(n_features)
        X = X[:, feat_perm]

    # Flip labels
    if flip_y and flip_y > 0:
        n_flip = int(round(float(flip_y) * X.shape[0]))
        if n_flip > 0:
            flip_idx = rng.choice(X.shape[0], size=(n_flip,), replace=False)
            # assign to random incorrect class
            new_y = rng.randint(0, n_classes, size=(n_flip,), dtype=np.int64)
            # ensure different
            same = new_y == y[flip_idx]
            # re-roll where same (one extra try is enough for typical n_classes)
            if np.any(same):
                new_y[same] = (new_y[same] + 1) % n_classes
            y[flip_idx] = new_y

    return _to_active_device((X.astype(dtype), y))
