import lunarlearn.core.backend.backend as backend
from lunarlearn.data.augmentation.utils import (_rand,
                                                _randint,
                                                _uniform,
                                                _check_choice,
                                                _ensure_ct,
                                                _as_xp,
                                                _restore_shape,
                                                _interp1d_ct,
                                                _mixup,
                                                _smooth1d,
                                                _permutation)
import numpy as np


# All transforms of this file take one series, a NumPy or CuPy array (T,) or (C, T) with C
# channels and T points, and follow the same rules:
# - The result has the shape of the input and stays on its device.
# - Transforms that compute new values return the backend dtype, or the one from the argument
#   dtype. This does not depend on whether the transform was drawn (probability p), so all
#   series of a batch match. TimeShift and Permutation only move points and keep the dtype.
# - The input is never changed. The result may be the input itself.
# - Random numbers come from np.random on the host: one seed, one result on CPU and GPU.
# - NaN is allowed. FrequencyDropout spreads it over its channel, and transforms that
#   interpolate to the neighbouring points.

_MODES = ("linear", "nearest")


# ----------------------------
# Augmentations
# ----------------------------

class Jitter:
    """
    Add normal noise with the mean 0 to every point: x + N(0, std^2).

    Parameters
    ----------
    std : float or sequence of float, default 0.01
        Standard deviation of the noise, one number or one per channel.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.

    Raises
    ------
    ValueError
        When called with a series whose number of channels does not match std.
    """
    def __init__(self, std=0.01, p=0.5, dtype=None):
        # Kept on the host, because the device may change before the call.
        self.std = backend.to_device(std, "cpu").astype(np.float64)
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        if _rand() >= self.p:
            return x
        C, T = X.shape
        std = self.std.reshape(-1, 1)  # (1, 1) or (C, 1)
        if len(std) not in (1, C):
            raise ValueError(
                f"Jitter got {len(std)} values of std for a series with {C} channels. "
                "Pass one value, or one per channel."
            )
        noise = np.random.normal(0.0, 1.0, size=(C, T)) * std
        Y = X + backend.get_array_module(X).asarray(noise, dtype=X.dtype)
        return _restore_shape(Y, x.ndim)


class Scaling:
    """
    Multiply the series by a random factor from N(1, sigma^2).

    Parameters
    ----------
    sigma : float, default 0.05
        Standard deviation of the factor.
    per_channel : bool, default False
        Draw a separate factor for each channel instead of one for all.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    """
    def __init__(self, sigma=0.05, per_channel=False, p=0.5, dtype=None):
        self.sigma = float(sigma)
        self.per_channel = bool(per_channel)
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        if _rand() >= self.p:
            return x
        factors = np.random.normal(1.0, self.sigma, size=(len(X) if self.per_channel else 1, 1))
        Y = X * backend.get_array_module(X).asarray(factors, dtype=X.dtype)
        return _restore_shape(Y, x.ndim)


class TimeShift:
    """
    Move all points by the same random number of steps. Points that leave one end come back
    at the other one.

    Parameters
    ----------
    max_shift : int, default 10
        The shift is a whole number from -max_shift to max_shift, both included.
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, max_shift=10, p=0.5):
        self.max_shift = int(max_shift)
        self.p = float(p)

    def __call__(self, x):
        xp = backend.get_array_module(x)
        x = xp.asarray(x)
        X = _ensure_ct(x)
        if _rand() >= self.p:
            return x
        T = int(X.shape[1])
        s = _randint(-self.max_shift, self.max_shift + 1)
        s = int(s % T) if T > 0 else 0
        Y = xp.roll(X, shift=s, axis=1)
        return _restore_shape(Y, x.ndim)


class WindowSlicing:
    """
    Cut out a random window and stretch it to the length of the series.

    Parameters
    ----------
    min_frac : float, default 0.7
        The length of the window is uniform in [min_frac, 1] of the series, rounded to whole
        points and at least 2.
    p : float, default 0.5
        Probability of the change.
    mode : str, default "linear"
        Interpolation, "linear" or "nearest".
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.

    Raises
    ------
    ValueError
        If mode has another value.
    """
    def __init__(self, min_frac=0.7, p=0.5, mode="linear", dtype=None):
        self.min_frac = float(min_frac)
        self.p = float(p)
        self.mode = _check_choice("mode", mode, _MODES)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        C, T = X.shape
        if _rand() >= self.p or T < 2:
            return x

        frac = _uniform(self.min_frac, 1.0)
        L = max(2, int(round(frac * T)))
        start = _randint(0, T - L + 1)
        win = X[:, start:start+L]

        # resample back to T
        t_src = backend.get_array_module(X).linspace(0, L - 1, T, dtype=X.dtype)
        Y = _interp1d_ct(win, t_src, mode=self.mode)
        return _restore_shape(Y, x.ndim)


class Permutation:
    """
    Split the series into segments and put them together in a random order.

    Parameters
    ----------
    n_segments : int, default 4
        Number of segments, at least 2 and at most the number of points. Their lengths differ
        by at most one point.
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, n_segments=4, p=0.5):
        self.n = int(n_segments)
        self.p = float(p)

    def __call__(self, x):
        xp = backend.get_array_module(x)
        x = xp.asarray(x)
        X = _ensure_ct(x)
        if _rand() >= self.p:
            return x
        C, T = X.shape
        n = max(2, min(self.n, T))
        # segment boundaries
        cuts = [i * T // n for i in range(n + 1)]
        segs = [X[:, a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
        Y = xp.concatenate([segs[i] for i in _permutation(n)], axis=1)
        return _restore_shape(Y, x.ndim)


class TimeMask:
    """
    Replace a random window of the series by a constant, in all channels.

    Parameters
    ----------
    max_frac : float, default 0.2
        The length of the window is uniform in [0, max_frac] of the series, rounded to whole
        points and at least 1.
    value : float, default 0.0
        New value of the points.
    p : float, default 0.5
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    """
    def __init__(self, max_frac=0.2, value=0.0, p=0.5, dtype=None):
        self.max_frac = float(max_frac)
        self.value = value
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        C, T = X.shape
        if _rand() >= self.p or T < 2:
            return x
        L = max(1, int(round(_uniform(0.0, self.max_frac) * T)))
        start = _randint(0, max(1, T - L + 1))
        Y = X.copy()
        Y[:, start:start+L] = self.value
        return _restore_shape(Y, x.ndim)


class TimeWarp:
    """
    Speed up some parts of the series and slow down others. Both ends stay in place.

    The speed is v = exp(m), where m is a moving average of noise from N(0, sigma^2). It is
    always positive, so the time never goes back. Point i of the result is read at the time
        t_i = (T - 1) (v_1 + .. + v_i) / (v_1 + .. + v_(T-1)),  t_0 = 0,
    which goes from 0 to T - 1. With sigma = 0 all steps are equal and nothing changes.

    Parameters
    ----------
    sigma : float, default 0.2
        Standard deviation of the noise. Larger values change the speed more.
    smooth : int, default 9
        Number of points in the moving average. A larger window gives longer and weaker
        changes, because averaging makes the noise smaller.
    p : float, default 0.3
        Probability of the change.
    mode : str, default "linear"
        Interpolation, "linear" or "nearest".
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.

    Raises
    ------
    ValueError
        If mode has another value.
    """
    def __init__(self, sigma=0.2, smooth=9, p=0.3, mode="linear", dtype=None):
        self.sigma = float(sigma)
        self.smooth = int(smooth)
        self.p = float(p)
        self.mode = _check_choice("mode", mode, _MODES)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        C, T = X.shape
        if _rand() >= self.p or T < 3:
            return x

        # The curve has only T numbers, so the host computes it in full precision.
        noise = np.random.normal(0.0, self.sigma, size=T)
        speed = np.exp(_smooth1d(noise, k=self.smooth))  # positive
        cum = np.cumsum(speed) - speed[0]  # starts at 0
        # map output indices -> input indices
        t_src = backend.get_array_module(X).asarray(cum / cum[-1] * (T - 1), dtype=X.dtype)
        Y = _interp1d_ct(X, t_src, mode=self.mode)
        return _restore_shape(Y, x.ndim)


class MagnitudeWarp:
    """
    Multiply the series by a smooth random curve: x(t) exp(m(t)).

    m is a moving average of noise from N(0, sigma^2), so the factors are positive.

    Parameters
    ----------
    sigma : float, default 0.2
        Standard deviation of the noise. With 0 nothing changes.
    smooth : int, default 9
        Number of points in the moving average. A larger window gives longer and weaker
        changes, because averaging makes the noise smaller.
    per_channel : bool, default False
        Draw a separate curve for each channel instead of one for all.
    p : float, default 0.3
        Probability of the change.
    dtype : dtype, optional
        Dtype of the result, by default the one of the backend.
    """
    def __init__(self, sigma=0.2, smooth=9, per_channel=False, p=0.3, dtype=None):
        self.sigma = float(sigma)
        self.smooth = int(smooth)
        self.per_channel = bool(per_channel)
        self.p = float(p)
        self.dtype = dtype

    def __call__(self, x):
        x = _as_xp(x, self.dtype)
        X = _ensure_ct(x)
        C, T = X.shape
        if _rand() >= self.p or T < 2:
            return x

        noise = np.random.normal(0.0, self.sigma, size=(C if self.per_channel else 1, T))
        S = np.exp([_smooth1d(n, k=self.smooth) for n in noise])  # (C,T) or (1,T)
        Y = X * backend.get_array_module(X).asarray(S, dtype=X.dtype)
        return _restore_shape(Y, x.ndim)


class FrequencyDropout:
    """
    Remove a random band of frequencies, the same in all channels.

    The Fourier transform of a real series has K = T // 2 + 1 frequencies, from 0 (the mean of
    the series) to the highest one. The band can lie anywhere among them. Series with fewer
    than 4 points are only converted.

    Parameters
    ----------
    drop_frac : float, default 0.1
        Width of the band as a share of K, rounded to whole frequencies and at least 1.
    p : float, default 0.2
        Probability of the change.
    """
    def __init__(self, drop_frac=0.1, p=0.2):
        self.drop_frac = float(drop_frac)
        self.p = float(p)

    def __call__(self, x):
        x = _as_xp(x)
        X = _ensure_ct(x)
        C, T = X.shape
        if _rand() >= self.p or T < 4:
            return x

        # rfft over time
        xp = backend.get_array_module(X)
        F = xp.fft.rfft(X, axis=1)
        K = int(F.shape[1])
        band = min(K, max(1, int(round(self.drop_frac * K))))
        start = _randint(0, K - band + 1)
        F[:, start:start+band] = 0
        Y = xp.fft.irfft(F, n=T, axis=1).astype(X.dtype)
        return _restore_shape(Y, x.ndim)


# ----------------------------
# Batch-level MixUp (sequence-level)
# ----------------------------

def timeseries_mixup_batch(X, y, alpha=0.2, num_classes=None):
    """
    Blend each series of a batch with another one, and their labels in the same proportion.

    With one lambda ~ Beta(alpha, alpha) and one random permutation of the batch:
        X' = lambda X + (1 - lambda) X[perm]
        y' = lambda y + (1 - lambda) y[perm]
    CrossEntropy takes only class numbers. Train with KLDivergence()(softmax(logits), y'), which
    has the same gradient as the cross-entropy with the soft labels y'.

    Args:
        X (array or Tensor): Batch (N, C, T) or (N, T). Integers are only cast.
        y (array or Tensor): One-hot or soft labels (N, K), or class numbers (N,) together
            with num_classes. Floating-point y without num_classes are also targets of
            a regression, of any shape (N, ...). It is on the same device as X.
        alpha (float): Strength of the mix. Small values give lambda close to 0 or 1, the
            value 1 a uniform lambda, and 0 returns the batch unmixed.
        num_classes (int, optional): Number of classes K. Required for integer labels.

    Returns:
        tuple: (X', y') in the backend dtype, on the device of the inputs. A Tensor gives
        a Tensor, without a gradient.

    Raises:
        ValueError: If alpha < 0, if integer labels come without num_classes, or if a class
            number is out of range.
    """
    return _mixup(X, y, alpha, num_classes, _as_xp)
