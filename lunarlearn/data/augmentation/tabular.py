import lunarlearn.core.backend.backend as backend
from lunarlearn.data.augmentation.utils import (_rand,
                                                _randint,
                                                _as_xp,
                                                _ensure_2d,
                                                _ensure_row,
                                                _mixup,
                                                _neighbor_indices,
                                                _per_feature,
                                                _sample_indices_weighted)
import math
import numpy as np


# Sections 1 and 2 transform one row (F,) of a table, a NumPy or CuPy array. Their rules:
# - The result stays on the device of the input. It has the backend dtype, or the one from the
#   argument dtype, also when the transform was not drawn (probability p).
# - The input is never changed. The result may be the input itself.
# - Random numbers come from np.random on the host: one seed, one result on CPU and GPU.
# - NaN stays in its feature.
# Statistics of the features, e.g. feature_std, are kept on the host, because the device may
# change before the call.


# ----------------------------
# 1) Numeric feature perturbations
# ----------------------------

class GaussianJitter:
    """
    Add normal noise in proportion to the spread of each feature: x + N(0, (sigma std)^2).

    Parameters
    ----------
    sigma : float, default 0.05
        Strength of the noise, as a share of feature_std.
    feature_std : float or sequence of float
        Standard deviation of each feature (F,) in the training set, e.g. X_train.std(axis=0),
        or one number for all features. Required.
    p : float, default 0.5
        Probability of the change.
    eps : float, default 1e-8
        Not used. It was the smallest deviation computed from a single row.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.

    Raises
    ------
    ValueError
        If feature_std is missing, or when called with a row with another number of features.
    """
    def __init__(self, sigma=0.05, feature_std=None, p=0.5, eps=1e-8, dtype=None):
        if feature_std is None:
            raise ValueError(
                "GaussianJitter needs feature_std: a single row has no standard deviation. "
                "Compute it from the training set, e.g. feature_std=X_train.std(axis=0)."
            )
        self.sigma = float(sigma)
        self.p = float(p)
        self.eps = float(eps)
        self.dtype = dtype
        self.feature_std = backend.to_device(feature_std, "cpu").astype(np.float64)

    def __call__(self, x):
        X = _ensure_row(x, self.dtype, "GaussianJitter")
        if _rand() >= self.p:
            return X
        std = _per_feature(self.feature_std, "feature_std", X)
        noise = np.random.normal(0.0, 1.0, size=X.shape)
        return X + backend.get_array_module(X).asarray(noise, dtype=X.dtype) * (self.sigma * std)


class FeatureScalingJitter:
    """
    Multiply each feature by its own random factor from N(1, sigma^2).

    Parameters
    ----------
    sigma : float, default 0.03
        Standard deviation of the factors.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    """
    def __init__(self, sigma=0.03, p=0.5, dtype=None):
        self.sigma = float(sigma)
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        X = _ensure_row(x, self.dtype, "FeatureScalingJitter")
        if _rand() >= self.p:
            return X
        m = np.random.normal(1.0, self.sigma, size=X.shape)
        return X * backend.get_array_module(X).asarray(m, dtype=X.dtype)


class QuantizationNoise:
    """
    Round each feature to a grid, like a sensor with a limited resolution:
    round(x / step) * step.

    Parameters
    ----------
    step : float or sequence of float, optional
        Distance between the values of the grid, one number or one per feature (F,).
    q : float, default 0.02
        Without step, the grid has the step q * feature_std.
    feature_std : float or sequence of float, optional
        Standard deviation of each feature in the training set, e.g. X_train.std(axis=0), or
        one number for all features. Required without step.
    p : float, default 0.3
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    eps : float, default 1e-8
        Smallest step, so that a constant feature does not divide by 0.

    Raises
    ------
    ValueError
        If both step and feature_std are missing, or when called with a row with another
        number of features.
    """
    def __init__(self, step=None, q=0.02, feature_std=None, p=0.3, dtype=None, eps=1e-8):
        if step is None and feature_std is None:
            raise ValueError(
                "QuantizationNoise needs step or feature_std: a single row has no standard "
                "deviation. Pass the step of the grid, or compute the deviations from the "
                "training set, e.g. feature_std=X_train.std(axis=0)."
            )
        self.step = None if step is None else backend.to_device(step, "cpu").astype(np.float64)
        self.q = float(q)
        self.feature_std = (
            None if feature_std is None
            else backend.to_device(feature_std, "cpu").astype(np.float64)
        )
        self.p = float(p)
        self.dtype = dtype
        self.eps = float(eps)

    def __call__(self, x):
        X = _ensure_row(x, self.dtype, "QuantizationNoise")
        if _rand() >= self.p:
            return X
        if self.step is not None:
            name, step = "step", self.step
        else:
            name, step = "feature_std", self.q * self.feature_std
        step = _per_feature(np.maximum(step, self.eps), name, X)
        return backend.get_array_module(X).round(X / step) * step


# ----------------------------
# 2) Missingness / corruption
# ----------------------------

class FeatureDropout:
    """
    Replace random features by a value that stands for missing data.

    Parameters
    ----------
    p_feat : float, default 0.05
        Probability that a feature is replaced, for each one separately.
    missing_value : float, default 0.0
        New value of these features. It may be NaN.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    """
    def __init__(self, p_feat=0.05, missing_value=0.0, p=0.5, dtype=None):
        self.p_feat = float(p_feat)
        self.missing_value = missing_value
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        X = _ensure_row(x, self.dtype, "FeatureDropout")
        if _rand() >= self.p:
            return X
        xp = backend.get_array_module(X)
        mask = np.random.rand(X.shape[0]) < self.p_feat
        # allow NaN missingness
        return xp.where(xp.asarray(mask), xp.asarray(self.missing_value, dtype=X.dtype), X)


class RandomImputationNoise:
    """
    Fill missing features with imputed values and noise: impute_values + N(0, noise_sigma^2).

    Without the noise, every row with a missing feature would get exactly the same number.
    Features that are not missing stay as they are.

    Parameters
    ----------
    impute_values : float or sequence of float
        Value for each feature (F,), e.g. its mean in the training set, or one number for all.
    noise_sigma : float, default 0.02
        Standard deviation of the noise, in the units of the features.
    missing_value : float, default 0.0
        Value that marks a missing feature. It may be NaN.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.

    Raises
    ------
    ValueError
        When called with a row with another number of features than impute_values.
    """
    def __init__(self, impute_values, noise_sigma=0.02, missing_value=0.0, p=0.5, dtype=None):
        self.impute = backend.to_device(impute_values, "cpu").astype(np.float64)  # (F,)
        self.sigma = float(noise_sigma)
        self.missing_value = missing_value
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        X = _ensure_row(x, self.dtype, "RandomImputationNoise")
        if _rand() >= self.p:
            return X
        xp = backend.get_array_module(X)
        imp = _per_feature(self.impute, "impute_values", X)
        if math.isnan(self.missing_value):
            miss = xp.isnan(X)
        else:
            miss = X == xp.asarray(self.missing_value, dtype=X.dtype)
        if xp.any(miss):
            noise = np.random.normal(0.0, self.sigma, size=X.shape)
            X = xp.where(miss, imp + xp.asarray(noise, dtype=X.dtype), X)
        return X


# ----------------------------
# 3) Resampling / synthetic minority
# ----------------------------
# These functions take a whole table X (N, F) with labels y (N,). The result stays on the device
# of X, and the rows are drawn on the host, as in the sections above.

def _check_labels(X, y):
    """Return the labels (N,) of the rows of X as an array."""
    y = backend.get_array_module(X).asarray(y)
    if y.shape[:1] != X.shape[:1]:
        raise ValueError(
            f"y must have one entry for each of the {len(X)} rows of X, got the shape {y.shape}"
        )
    return y


def bootstrap_resample(X, y=None, n_samples=None):
    """
    Draw rows with replacement, each with the same probability.

    Args:
        X (array): Table (N, F).
        y (array, optional): Labels or targets (N, ...). They are drawn together with the rows.
        n_samples (int, optional): Number of rows of the result, by default N.

    Returns:
        array or tuple: X (n_samples, F), or (X, y) if y was given, in the dtypes of the inputs.

    Raises:
        ValueError: If X is not a table, or if y has another number of rows.
    """
    X = _ensure_2d(X)
    if y is not None:
        y = _check_labels(X, y)
    N = int(X.shape[0])
    if n_samples is None:
        n_samples = N
    idx = np.random.randint(0, N, size=int(n_samples))
    return _take_rows(X, y, idx)


def _take_rows(X, y, idx):
    """Return the rows with the numbers idx (NumPy) of X, or of X and y."""
    idx = backend.get_array_module(X).asarray(idx)
    return X[idx] if y is None else (X[idx], y[idx])


def _prepare_oversampling(X, y, minority_class, n_samples, **neighbors):
    """
    Check the arguments shared by SMOTE, Borderline-SMOTE and ADASYN.

    Returns:
        tuple: X in the backend dtype, y in int64, the class to oversample, the numbers (M,) of
        its rows and the number of new rows. The last one is 0 if there is nothing to add.
    """
    X = _as_xp(_ensure_2d(X))
    xp = backend.get_array_module(X)
    y = _check_labels(X, y)
    if y.ndim != 1:
        raise ValueError(f"y must be class numbers with shape (N,), got {y.shape}")
    y = y.astype(xp.int64)
    for name, value in neighbors.items():
        if int(value) < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if not xp.isfinite(X).all():
        raise ValueError(
            "X contains NaN or inf, so the distances between rows are not defined. "
            "Fill in or remove these values first."
        )

    classes, counts = xp.unique(y, return_counts=True)
    if minority_class is None:
        minority_class = int(classes[int(xp.argmin(counts))])
    minority_class = int(minority_class)

    own = xp.where(y == minority_class)[0]
    M = int(own.shape[0])
    if M == 0:
        raise ValueError(
            f"minority_class={minority_class} does not appear in y. "
            f"The classes are {classes.tolist()}."
        )
    if n_samples is None:
        # default: balance to majority class
        n_samples = int(xp.max(counts)) - M
    # A class with one sample has no neighbours, so there is no segment for a new point.
    return X, y, minority_class, own, max(0, int(n_samples)) if M > 1 else 0


def _append_synthetic(X, y, own, starts, k):
    """
    Add one new row for each entry of starts (NumPy), on a segment between two rows of the class.

    A new row is a + lambda (b - a), where a is the row own[start], b is one of its k nearest
    rows of the same class, each with the same probability, and lambda is uniform in [0, 1).
    """
    xp = backend.get_array_module(X)
    A = X[own]
    nn = _neighbor_indices(A, A, k, xp.arange(len(A)))  # (M,k)

    # All draws at once, so the GPU gets one expression instead of one per new row.
    n = len(starts)
    starts = xp.asarray(starts)
    chosen = xp.asarray(np.random.randint(0, nn.shape[1], size=n))
    lam = xp.asarray(np.random.rand(n, 1), dtype=X.dtype)
    a, b = A[starts], A[nn[starts, chosen]]  # (n,F)
    gen = a + lam * (b - a)

    return xp.concatenate([X, gen]), xp.concatenate([y, xp.repeat(y[own[:1]], len(gen))])


def _count_opponents(X, y, own, m):
    """
    Count for every row of a class how many of its m nearest rows have another class.

    Returns the counts (M,) as a NumPy array, and m limited to the N - 1 other rows.
    """
    nn = _neighbor_indices(X[own], X, m, own)  # (M,m)
    opponents = (y[nn] != y[own][:, None]).sum(axis=1)
    return backend.to_device(opponents, "cpu"), nn.shape[1]


def smote_resample(X, y, minority_class=None, k=5, n_samples=None):
    """
    SMOTE: add synthetic rows of a rare class between its real rows (Chawla et al., 2002).

    A new row is x + lambda (z - x), where x is a random row of the class, z one of its k
    nearest neighbours in this class, and lambda is uniform in [0, 1). Distances are Euclidean,
    so features should have similar scales.

    Args:
        X (array): Table (N, F) without NaN and inf.
        y (array): Class numbers (N,).
        minority_class (int, optional): Class to oversample, by default the rarest one.
        k (int): Number of neighbours, limited to the other rows of the class.
        n_samples (int, optional): Number of new rows. By default the class becomes as large as
            the largest one.

    Returns:
        tuple: (X, y) with the original rows first and the new ones after them, X in the
        backend dtype and y in int64. If the class has only one row, nothing is added.

    Raises:
        ValueError: If X is not a table or contains NaN or inf, if y does not match it, if the
            class does not appear in y, or if k < 1.
    """
    X, y, minority_class, own, n = _prepare_oversampling(X, y, minority_class, n_samples, k=k)
    if n == 0:
        return X, y
    starts = np.random.randint(0, len(own), size=n)
    return _append_synthetic(X, y, own, starts, k)


def borderline_smote_resample(X, y, minority_class=None, k=5, m=10, n_samples=None):
    """
    Borderline-SMOTE1: SMOTE that starts only from rows near the border (Han et al., 2005).

    For each row of the class, m' of its m nearest rows in the whole table have another class.
    The row is in danger if m / 2 <= m' < m. New rows start only from these. With m' < m / 2 a
    row is safe, and with m' = m it is taken for noise. If no row is in danger, the result is
    that of smote_resample.

    Args:
        X (array): Table (N, F) without NaN and inf.
        y (array): Class numbers (N,).
        minority_class (int, optional): Class to oversample, by default the rarest one.
        k (int): Number of neighbours for new rows, limited to the other rows of the class.
        m (int): Number of neighbours for the test of danger, limited to N - 1.
        n_samples (int, optional): Number of new rows. By default the class becomes as large as
            the largest one.

    Returns:
        tuple: (X, y) as in smote_resample.

    Raises:
        ValueError: As in smote_resample, and if m < 1.
    """
    X, y, minority_class, own, n = _prepare_oversampling(X, y, minority_class, n_samples, k=k, m=m)
    if n == 0:
        return X, y
    opponents, m = _count_opponents(X, y, own, m)
    danger = np.flatnonzero((2 * opponents >= m) & (opponents < m))
    if len(danger) == 0:
        danger = np.arange(len(own))  # no border: start from every row, as SMOTE
    starts = danger[np.random.randint(0, len(danger), size=n)]
    return _append_synthetic(X, y, own, starts, k)


def adasyn_resample(X, y, minority_class=None, m=10, n_samples=None):
    """
    ADASYN: SMOTE with more new rows where the class is hard to learn (He et al., 2008).

    Row i of the class has the ratio r_i = (rows of other classes among its m nearest) / m. Of
    the G new rows, g_i = G r_i / sum(r) start from row i. These numbers are rounded down, and
    the missing rows go to the largest r_i, so that exactly G rows are added. If no row has
    a neighbour of another class, the result is that of smote_resample.

    Args:
        X (array): Table (N, F) without NaN and inf.
        y (array): Class numbers (N,).
        minority_class (int, optional): Class to oversample, by default the rarest one.
        m (int): Number of neighbours for r_i, limited to N - 1. A new row lies between a row
            and one of its 5 nearest neighbours in the class.
        n_samples (int, optional): Number of new rows G. By default the class becomes as large
            as the largest one.

    Returns:
        tuple: (X, y) as in smote_resample.

    Raises:
        ValueError: As in smote_resample, with m instead of k.
    """
    X, y, minority_class, own, n = _prepare_oversampling(X, y, minority_class, n_samples, m=m)
    if n == 0:
        return X, y
    opponents, m = _count_opponents(X, y, own, m)
    total = int(opponents.sum())
    if total == 0:
        return smote_resample(X, y, minority_class=minority_class, k=5, n_samples=n)

    # g_i = n r_i / sum(r), where m cancels. Whole numbers give the exact floor.
    alloc = n * opponents.astype(np.int64) // total
    # Rounding down loses less than one row for each r_i > 0, so no row gets two extra ones.
    hardest = np.argsort(-opponents, kind="stable")
    alloc[hardest[:n - int(alloc.sum())]] += 1
    starts = np.repeat(np.arange(len(own)), alloc)
    return _append_synthetic(X, y, own, starts, k=5)


# ----------------------------
# 4) Mixing (batch-level)
# ----------------------------

def tabular_mixup_batch(X, y, alpha=0.2, num_classes=None):
    """
    Blend each row of a batch with another one, and their labels in the same proportion.

    With one lambda ~ Beta(alpha, alpha) and one random permutation of the batch:
        X' = lambda X + (1 - lambda) X[perm]
        y' = lambda y + (1 - lambda) y[perm]
    CrossEntropy takes only class numbers. Train with KLDivergence()(softmax(logits), y'), which
    has the same gradient as the cross-entropy with the soft labels y'.

    Args:
        X (array or Tensor): Batch (N, F). Categories should be one-hot, because a mean of
            category numbers is another category.
        y (array or Tensor): One-hot or soft labels (N, K), or class numbers (N,) together
            with num_classes. Targets of a regression must be floating point, without
            num_classes. It is on the same device as X.
        alpha (float): Strength of the mix. Small values give lambda close to 0 or 1, the
            value 1 a uniform lambda, and 0 returns the batch unmixed.
        num_classes (int, optional): Number of classes K. Required for integer labels.

    Returns:
        tuple: (X', y') in the backend dtype, on the device of the inputs. A Tensor gives
        a Tensor, without a gradient.

    Raises:
        ValueError: If alpha < 0, if X is not a table, if integer labels come without
            num_classes, or if a class number is out of range.
    """
    return _mixup(X, y, alpha, num_classes, lambda rows: _as_xp(_ensure_2d(rows)))


# ----------------------------
# 5) Category-safe augmentations (encoded categories)
# ----------------------------

class CategorySwapWithinClass:
    """
    Take some categories of a row from a random reference row of the same class.

    All replaced categories come from one row, the donor. Classes with fewer than two reference
    rows are left alone. The sample is a tuple (x, y, ...) or a dict with the row under "x" or
    "X" and the label under "y" or "label". The other fields stay as they are.

    Parameters
    ----------
    X_ref : array
        Reference rows (N, F), e.g. the training set. They are kept on the host.
    y_ref : array
        Class numbers (N,) of these rows.
    cat_idx : iterable of int
        Columns with categories.
    p_row : float, default 0.3
        Probability of the change.
    p_cat : float, default 0.5
        Probability that a category of a changed row is replaced, for each column separately.

    Raises
    ------
    ValueError
        If X_ref is not a table, or if y_ref has another number of rows.
    TypeError, KeyError
        When called with a sample of another form.
    """
    def __init__(self, X_ref, y_ref, cat_idx, p_row=0.3, p_cat=0.5):
        self.Xr = _ensure_2d(backend.to_device(X_ref, "cpu"))
        self.yr = _check_labels(self.Xr, backend.to_device(y_ref, "cpu")).astype(np.int64)
        # Row numbers of each class, so that a call does not have to search all labels. The
        # sorted order is cut where the next class starts.
        order = np.argsort(self.yr, kind="stable")
        classes, first = np.unique(self.yr[order], return_index=True)
        self._pools = dict(zip(classes.tolist(), np.split(order, first[1:]), strict=True))
        self.cat_idx = [int(i) for i in cat_idx]
        self.p_row = float(p_row)
        self.p_cat = float(p_cat)

    def __call__(self, sample):
        # sample can be (x,y) or dict with keys
        if isinstance(sample, dict):
            x_key = "x" if "x" in sample else "X"
            y_key = "y" if "y" in sample else "label"
            if x_key not in sample or y_key not in sample:
                raise KeyError("dict sample must contain x/X and y/label for CategorySwapWithinClass")
            return {**sample, x_key: self._swap(sample[x_key], sample[y_key])}

        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise TypeError("CategorySwapWithinClass expects (x,y) or dict sample")
        return (self._swap(sample[0], sample[1]), *sample[1:])

    def _swap(self, x, y):
        """Return the row x (F,) of the class y with categories of a donor."""
        if _rand() >= self.p_row:
            return x
        pool_idx = self._pools.get(int(y), ())
        if len(pool_idx) <= 1:
            return x

        donor = self.Xr[pool_idx[_randint(0, len(pool_idx))]]
        columns = [ci for ci in self.cat_idx if _rand() < self.p_cat]
        xp = backend.get_array_module(x)
        out = xp.array(x)  # a copy
        out[columns] = xp.asarray(donor[columns], dtype=out.dtype)
        return out


def rare_category_sample_weights(X, cat_idx, power=1.0, eps=1e-6):
    """
    Return weights that are large for rows with rare categories.

        weight(row) = mean over the columns of 1 / count(category in this column)^power

    Args:
        X (array): Table (N, F) with categories as whole numbers.
        cat_idx (iterable of int): Columns with categories. Without any, all weights are 1.
        power (float): 0 gives equal weights. Larger values prefer rare categories more.
        eps (float): Added to the counts.

    Returns:
        array: Weights (N,) in the backend dtype, on the device of X. Their sum is not 1.

    Raises:
        ValueError: If X is not a table.
    """
    X = _ensure_2d(X)
    xp = backend.get_array_module(X)
    cat_idx = [int(i) for i in cat_idx]

    N = int(X.shape[0])
    w = xp.zeros((N,), dtype=backend.DTYPE)

    for ci in cat_idx:
        col = X[:, ci].astype(xp.int64)
        # inverse[i] is the position of the category of row i in the list of categories.
        _, inverse, counts = xp.unique(col, return_inverse=True, return_counts=True)
        freq = counts[inverse].astype(backend.DTYPE)  # (N,)
        w += 1.0 / xp.power(freq + eps, power)

    w = w / float(len(cat_idx)) if cat_idx else xp.ones((N,), dtype=backend.DTYPE)
    return w


def rare_category_resample(X, y=None, cat_idx=None, n_samples=None, power=1.0):
    """
    Draw rows with replacement, more often those with rare categories.

    The probability of a row is proportional to rare_category_sample_weights.

    Args:
        X (array): Table (N, F) with categories as whole numbers.
        y (array, optional): Labels or targets (N, ...). They are drawn together with the rows.
        cat_idx (iterable of int, optional): Columns with categories. Without them every row
            has the same chance, as in bootstrap_resample.
        n_samples (int, optional): Number of rows of the result, by default N.
        power (float): Strength of the preference for rare categories.

    Returns:
        array or tuple: X (n_samples, F), or (X, y) if y was given, in the dtypes of the inputs.

    Raises:
        ValueError: If X is not a table, or if y has another number of rows.
    """
    X = _ensure_2d(X)
    if cat_idx is None:
        # fallback: uniform bootstrap
        return bootstrap_resample(X, y, n_samples=n_samples)
    if y is not None:
        y = _check_labels(X, y)
    if n_samples is None:
        n_samples = int(X.shape[0])

    w = rare_category_sample_weights(X, cat_idx=cat_idx, power=power)
    return _take_rows(X, y, _sample_indices_weighted(w, n=int(n_samples)))
