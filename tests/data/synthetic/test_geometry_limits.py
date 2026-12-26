"""Bounds before sampling, merge feasibility and subpixel masks (F6.8N)."""

import math

import numpy as np
import pytest

from lunarlearn.data.synthetic import (
    make_bouncing_shapes,
    make_bouncing_shapes_tracking,
    make_shapes_caption,
    make_shapes_detection_occluded,
    utils,
)
from tests.data.synthetic.test_image_edges import GENERATORS

pytestmark = pytest.mark.usefixtures("lunar")

MOTION = [
    (make_bouncing_shapes, {"n_objects_range": (1, 2)}),
    (make_bouncing_shapes_tracking, {"n_objects": 2}),
]


@pytest.mark.parametrize("make, options", MOTION)
def test_radius_before_draw(make, options, monkeypatch):
    class NoDraw(np.random.RandomState):
        def uniform(self, *args, **kwargs):
            pytest.fail("invalid geometry reached uniform")

        def randint(self, *args, **kwargs):
            pytest.fail("invalid geometry reached randint")

    monkeypatch.setitem(make.__globals__, "_get_rng", NoDraw)
    limit = 31 / (2 + math.sqrt(2))
    for radii in [(5, 10), (0, 1), (-1, 1), (np.nan, 2), (1, np.inf),
                  (1, np.nan), (np.inf, 2), (1, 0), (1, np.nextafter(limit, np.inf).item())]:
        for count, seed in [(1, 0), (20, 7)]:
            with pytest.raises(ValueError) as error:
                make(count, seq_len=2, frame_size=32, radius_range=radii, random_state=seed, **options)
            message = str(error.value)
            assert "frame_size=32" in message and str(radii) in message
            assert str(limit) in message


@pytest.mark.parametrize("make, options", MOTION)
def test_maximum_radius(make, options):
    for count, radius in [(1, 15.5), (2, 31 / (2 + math.sqrt(2)))]:
        kw = {"n_objects": count} if "n_objects" in options else {"n_objects_range": (count, count)}
        make(1, seq_len=2, frame_size=32, radius_range=(radius, radius), random_state=1, **kw)


@pytest.mark.parametrize("make, options", [
    (make_bouncing_shapes, {"n_objects_range": (1, 1)}),
    (make_bouncing_shapes_tracking, {"n_objects": 1}),
])
def test_single_radius_limit(make, options):
    with pytest.raises(ValueError, match="15.5"):
        make(1, seq_len=2, frame_size=32, radius_range=(1, 16), random_state=0, **options)


@pytest.mark.parametrize("count, growth", [(2, 2.5), (3, 1.6)])
def test_skipped_merge(count, growth, monkeypatch):
    # Side 16: radius 10 exceeds half the side. Radius 6.4 fits alone,
    # but 6.4 + 4 exceeds the pair limit 32 / (2 + sqrt(2)).
    draws = []

    class MotionRNG(np.random.RandomState):
        def uniform(self, low, high):
            if (low, high) == (0, 1):
                draws.append(1)
            return super().uniform(low, high)

    monkeypatch.setitem(make_bouncing_shapes.__globals__, "_get_rng", MotionRNG)
    kw = dict(seq_len=5, frame_size=17, shapes=("circle",), radius_range=(4, 4),
              n_objects_range=(count, count), shuffle=False, random_state=0)
    expected, events = make_bouncing_shapes(1, **kw)
    frames, actual = make_bouncing_shapes(1, merge_prob=1, merge_growth=growth, **kw)
    assert 1 in events and len(draws) >= np.count_nonzero(events)
    np.testing.assert_array_equal(actual, events)
    np.testing.assert_array_equal(frames, expected)


@pytest.mark.parametrize("make, options", GENERATORS)
@pytest.mark.parametrize("dtype, scale", [(np.float32, 1e-8), (np.float64, 1e-17)])
def test_rounded_triangle(make, options, dtype, scale, monkeypatch):
    # A retry may otherwise draw a circle centered exactly on a pixel.
    class Triangles(np.random.RandomState):
        def randint(self, low, high=None, size=None, dtype=int):
            if (low, high) == (0, 3):
                return 2 if size is None else np.full(size, 2, dtype=dtype)
            return super().randint(low, high, size, dtype)

    monkeypatch.setitem(make.__globals__, "_get_rng", Triangles)
    if make is make_shapes_detection_occluded:
        # Keep centers away from clamped pixel coordinates where a tiny triangle can be valid.
        options = dict(options, crowd_radius=0)
    for seed in range(10):
        with pytest.raises(ValueError, match="shape_scale"):
            make(1, image_size=8, shape_scale=(scale, scale), dtype=dtype,
                 random_state=seed, background="none", noise_std=0, **options)


def test_two_rounded_vertices():
    y, x = np.indices((8, 8), dtype=np.float32)
    point = np.array([1, 6], dtype=np.float32)
    neighbor = np.array([np.nextafter(np.float32(1), np.float32(0)), 6], dtype=np.float32)
    assert not utils._point_in_triangle_mask(y, x, point, point, neighbor).any()
    # A nonzero area, however small, can still include the pixel at the vertex.
    other = np.array([1, np.nextafter(np.float32(6), np.float32(0))], dtype=np.float32)
    np.testing.assert_array_equal(utils._point_in_triangle_mask(y, x, point, other, neighbor),
                                  (y == 1) & (x == 6))


def test_caption_resamples_before_occlusion():
    for seed in range(10):
        samples = make_shapes_caption(
            10, image_size=8, n_objects_range=(1, 1), shape_scale=(0.12, 0.12),
            noise_std=0, background="none", random_state=seed,
        )
        assert all(sample["image"].any() for sample in samples)


def test_caption_attempt_limit(monkeypatch):
    calls = []

    def empty(yy, xx, *args, **kwargs):
        calls.append(1)
        return np.zeros_like(yy, dtype=bool)

    namespace = make_shapes_caption.__globals__
    monkeypatch.setitem(namespace, "_circle_mask", empty)
    monkeypatch.setitem(namespace, "_rotated_rect_mask", empty)
    monkeypatch.setitem(namespace, "_triangle_mask", lambda *a, **kw: (empty(*a, **kw), None))
    with pytest.raises(ValueError) as error:
        make_shapes_caption(1, image_size=8, shape_scale=(0.12, 0.12), random_state=0)
    assert len(calls) == 100
    assert "image_size=8" in str(error.value) and "0.12" in str(error.value)
