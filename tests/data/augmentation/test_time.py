"""Transforms of time series: moving average, warps, moved points and removed frequencies."""

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation import (
    FrequencyDropout,
    Jitter,
    MagnitudeWarp,
    Permutation,
    Scaling,
    TimeMask,
    TimeShift,
    TimeWarp,
    WindowSlicing,
)
from lunarlearn.data.augmentation.utils import _smooth1d
from tests.data.augmentation.checks import assert_image
from tests.data.dataloader.checks import host


def _series(channels=3, points=64, seed=0):
    return np.random.default_rng(seed).normal(0, 2, (channels, points))


def _moving_average(v, k):
    """
    Return the mean of the k points around each one, with k // 2 of them before it.

    np.pad reflects without the edge point and goes on back and forth if k is larger than v.
    """
    padded = np.pad(v, (k // 2, k - 1 - k // 2), mode="reflect")
    return np.array([padded[i:i + k].mean() for i in range(len(v))])


@pytest.fixture
def noise(monkeypatch):
    """Take np.random.normal from a separate generator, and return a second equal one."""
    monkeypatch.setattr(np.random, "normal", np.random.RandomState(5).normal)
    return np.random.RandomState(5)


# ===========================
# Smoothing and warps
# ===========================
@pytest.mark.parametrize("k", [1, 2, 3, 4, 9, 10, 64, 65, 200])
@pytest.mark.parametrize("points", [2, 5, 64])
def test_smooth(device, points, k):
    v = np.random.default_rng(1).normal(size=points)
    out = _smooth1d(backend.xp.asarray(v, dtype=backend.DTYPE), k)
    assert out.shape == (points,)
    assert_image(out, _moving_average(v, k), device=device)


def test_smooth_of_one_point_or_a_constant(lunar):
    np.testing.assert_array_equal(_smooth1d(np.array([3.0]), 5), [3.0])
    np.testing.assert_allclose(_smooth1d(np.full(8, 0.7), 4), 0.7, rtol=1e-12)


@pytest.mark.parametrize("smooth", [1, 4, 9, 100])
@pytest.mark.parametrize("per_channel", [False, True])
def test_magnitude_warp(lunar, noise, per_channel, smooth):
    """The scale is exp of smoothed noise, one curve for all channels or one for each."""
    x, sigma = _series(), 0.4
    out = MagnitudeWarp(sigma, smooth, per_channel=per_channel, p=1)(x)
    curves = noise.normal(0, sigma, (3 if per_channel else 1, 64))
    assert_image(out, x * np.exp([_moving_average(c, smooth) for c in curves]))


@pytest.mark.parametrize("smooth", [1, 4, 9, 100])
def test_time_warp(lunar, noise, smooth):
    """On the series 0, 1, .. the result is the map of the time itself."""
    t = TimeWarp(sigma=0.4, smooth=smooth, p=1)(np.arange(64.0))
    assert t.shape == (64,)
    assert t[0] == 0 and t[-1] == pytest.approx(63)
    # Its steps are proportional to the speed, exp of smoothed noise.
    speed = np.exp(_moving_average(noise.normal(0, 0.4, 64), smooth))[1:]
    np.testing.assert_allclose(np.diff(t), 63 * speed / speed.sum(), rtol=1e-8)


@pytest.mark.parametrize("mode", ["linear", "nearest"])
def test_time_warp_reads_the_series_at_the_warped_times(lunar, mode):
    x, transform = _series(), TimeWarp(sigma=0.5, p=1, mode=mode)
    backend.set_seed(3)
    t = TimeWarp(sigma=0.5, p=1)(np.arange(64.0))
    backend.set_seed(3)
    if mode == "linear":
        expected = np.stack([np.interp(t, np.arange(64), channel) for channel in x])
    else:
        expected = x[:, np.rint(t).astype(int)]
    assert_image(transform(x), expected)


def test_time_warp_never_goes_back(lunar):
    for _ in range(20):
        assert np.all(np.diff(TimeWarp(sigma=2, smooth=1, p=1)(np.arange(50.0))) > 0)


@pytest.mark.parametrize("transform", [
    Jitter(0, p=1), Scaling(0, p=1), Scaling(0, per_channel=True, p=1), TimeShift(0, p=1),
    WindowSlicing(1, p=1), WindowSlicing(1, mode="nearest", p=1), TimeWarp(0, p=1),
    TimeWarp(0, mode="nearest", p=1), MagnitudeWarp(0, p=1), MagnitudeWarp(0, per_channel=True, p=1),
], ids=lambda t: type(t).__name__)
def test_zero_strength_changes_nothing(device, transform):
    x = _series()
    out = transform(backend.xp.asarray(x, dtype=backend.DTYPE))
    assert_image(out, x, device=device)


# ===========================
# Noise and scale
# ===========================
def test_jitter(lunar):
    x, n = _series(points=4000), 4000
    noise = Jitter(0.5, p=1)(x) - x
    for std, values in (
        ([0.5] * 3, noise),
        ([0.1, 1, 4], Jitter([0.1, 1, 4], p=1)(x) - x),
        ([0.1, 1, 4], Jitter(np.array([[0.1], [1], [4]]), p=1)(x) - x),
    ):
        # Five standard errors: std / sqrt(n) for the mean and std / sqrt(2n) for the deviation.
        assert np.all(np.abs(values.mean(axis=1)) <= 5 * np.array(std) / np.sqrt(n))
        np.testing.assert_allclose(values.std(axis=1), std, rtol=5 / np.sqrt(2 * n))
    assert abs(np.corrcoef(noise)[0, 1]) < 5 / np.sqrt(n)


def test_jitter_with_the_deviations_of_other_channels(lunar):
    for std, channels in (([1, 2, 3], 2), ([1, 2, 3], 1), ([1, 2], 3)):
        with pytest.raises(ValueError):
            Jitter(std, p=1)(_series(channels))


@pytest.mark.parametrize("per_channel", [False, True])
def test_scaling(lunar, per_channel):
    x, sigma, n = _series(points=4), 0.3, 2000
    factors = np.array([Scaling(sigma, per_channel=per_channel, p=1)(x) / x for _ in range(n)])
    np.testing.assert_allclose(factors, np.broadcast_to(factors[:, :, :1], factors.shape))
    factors = factors[:, :, 0]
    assert np.all(np.abs(factors.mean(axis=0) - 1) <= 5 * sigma / np.sqrt(n))
    np.testing.assert_allclose(factors.std(axis=0), sigma, rtol=5 / np.sqrt(2 * n))
    correlation = np.corrcoef(factors.T)[0, 1]
    assert abs(correlation) < 5 / np.sqrt(n) if per_channel else correlation > 0.999


# ===========================
# Moved points
# ===========================
def test_time_shift(lunar):
    """Every shift from -3 to 3 appears, and all channels move together."""
    x = _series(points=10)
    expected = {s: np.roll(x, s, axis=1) for s in range(-3, 4)}
    seen = set()
    for _ in range(100):
        out = TimeShift(3, p=1)(x)
        found = [s for s, b in expected.items() if np.array_equal(out, b)]
        assert len(found) == 1
        seen.update(found)
    assert seen == set(expected)


def test_time_shift_longer_than_the_series(lunar):
    x = np.arange(5)
    results = {tuple(TimeShift(100, p=1)(x)) for _ in range(100)}
    assert results == {tuple(np.roll(x, s)) for s in range(5)}


@pytest.mark.parametrize(("points", "segments"), [(12, 3), (10, 3), (4, 9)])
def test_permutation(lunar, points, segments):
    """The result is made of the segments, in every order."""
    from itertools import permutations

    n = min(segments, points)
    x = np.stack([np.arange(points), 100 + np.arange(points)])
    # Segments differ by at most one point in length.
    cuts = [i * points // n for i in range(n + 1)]
    parts = [x[:, a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    orders = {np.concatenate([parts[i] for i in order], axis=1).tobytes()
              for order in permutations(range(n))}
    seen = {Permutation(segments, p=1)(x).tobytes() for _ in range(60 if n == 3 else 400)}
    assert seen == orders


@pytest.mark.parametrize("mode", ["linear", "nearest"])
def test_window_slicing(lunar, mode):
    """On the series 0, 1, .. the result shows the window: evenly spaced from start to end."""
    points, transform = 41, WindowSlicing(0.5, p=1, mode=mode)
    x = np.stack([np.arange(points), -np.arange(points)]).astype(float)
    starts, ends, lengths = [], [], []
    for _ in range(300):
        out = transform(x)
        first, last = out[0, 0], out[0, -1]
        expected = np.linspace(first, last, points)
        assert_image(out, np.stack([expected, -expected]), atol=1e-9 if mode == "linear" else 0.5)
        assert first == round(first) and last == round(last)
        starts.append(first)
        ends.append(last)
        lengths.append(last - first + 1)
    assert min(starts) == 0 and max(ends) == points - 1
    assert 0.5 * points - 0.5 <= min(lengths) < 0.6 * points
    assert 0.9 * points < max(lengths) <= points


def test_window_slicing_takes_every_window(lunar):
    """8 points have the windows of 4 to 8 points with 5, 4, 3, 2 and 1 starts."""
    transform, seen = WindowSlicing(0.5, p=1), set()
    for _ in range(400):
        out = transform(np.arange(8.0))
        seen.add((round(out[0]), round(out[-1])))
    assert seen == {(a, a + n - 1) for n in range(4, 9) for a in range(8 - n + 1)}


@pytest.mark.parametrize("cls", [WindowSlicing, TimeWarp])
def test_unknown_mode(lunar, cls):
    with pytest.raises(ValueError, match="mode.*nearest.*cubic"):
        cls(mode="cubic")


# ===========================
# Removed points and frequencies
# ===========================
def test_time_mask(lunar):
    points, share = 50, 0.4
    x, starts, ends, lengths = 1 + np.abs(_series(points=points)), [], [], []
    for _ in range(600):
        out = TimeMask(share, value=-7, p=1)(x)
        masked = (out == -7).all(axis=0)
        np.testing.assert_array_equal(out[:, ~masked], x[:, ~masked])
        where = np.flatnonzero(masked)
        assert 1 <= len(where) <= share * points
        assert where[-1] - where[0] + 1 == len(where)
        starts.append(where[0])
        ends.append(where[-1])
        lengths.append(len(where))
    assert min(starts) == 0 and max(ends) == points - 1
    # The length is uniform between 0 and 20 points: the mean 10 and the deviation 20 / sqrt(12).
    assert abs(np.mean(lengths) - 10) <= 5 * 20 / np.sqrt(12 * 600)
    assert max(lengths) == 20


@pytest.mark.parametrize("points", [64, 41])
def test_frequency_dropout(device, points):
    """One band of the spectrum is removed, the same in all channels, and the rest stays."""
    x = _series(points=points)
    spectrum, share = np.fft.rfft(x, axis=1), 0.2
    bins = spectrum.shape[1]
    band, starts = round(share * bins), set()
    transform = FrequencyDropout(share, p=1)
    active = backend.xp.asarray(x, dtype=backend.DTYPE)
    for _ in range(150 if device == "cpu" else 20):
        out = transform(active)
        assert out.shape == x.shape
        after = np.fft.rfft(host(out).astype(np.float64), axis=1)
        removed = np.flatnonzero(np.abs(after).max(axis=0) < 1e-3)
        assert len(removed) == band and removed[-1] - removed[0] + 1 == band
        expected = spectrum.copy()
        expected[:, removed] = 0
        np.testing.assert_allclose(after, expected, atol=1e-9 if device == "cpu" else 1e-3)
        starts.add(int(removed[0]))
    if device == "cpu":
        # From the mean of the series, bin 0, to the highest frequency.
        assert min(starts) == 0 and max(starts) == bins - band
