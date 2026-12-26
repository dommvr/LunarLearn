"""Synthetic images at the limits of pixel resolution and frame geometry."""

import math

import numpy as np
import pytest

from lunarlearn.data.synthetic import (
    make_attribute_binding,
    make_bouncing_shapes,
    make_bouncing_shapes_tracking,
    make_gaussian_blobs_segmentation,
    make_shapes,
    make_shapes_detection,
    make_shapes_detection_occluded,
    make_shapes_segmentation,
    make_shapes_shortcut,
)
from tests.data.dataloader.checks import host

pytestmark = pytest.mark.usefixtures("lunar")

ONE = {"min_objects": 1, "max_objects": 1}
GENERATORS = [
    (make_shapes, {"clutter": 0}),
    (make_shapes_shortcut, {"clutter": 0, "watermark_intensity": (0, 0)}),
    (make_shapes_detection, ONE),
    (make_shapes_detection_occluded, ONE),
    (make_shapes_segmentation, ONE),
]


@pytest.mark.parametrize("make, options", GENERATORS)
@pytest.mark.parametrize("scale", [pytest.param(0.12, marks=pytest.mark.xfail(strict=True, reason="K-867")), 1.0])
def test_shape_has_pixels(make, options, scale):
    result = make(
        32, image_size=8, shape_scale=(scale, scale), background="none", noise_std=0,
        random_state=3, **options,
    )
    if isinstance(result, tuple):
        images, labels = result
        assert set(labels) == {0, 1, 2}
        assert (images > 0).any(axis=(1, 2, 3)).all()
    else:
        for sample in result:
            painted = sample["image"][0] > 0
            assert painted.any()
            if "mask" in sample:
                np.testing.assert_array_equal(sample["mask"] > 0, painted)
            else:
                assert sample["labels"].shape == (1,)
                (x1, y1, x2, y2), = sample["boxes"]
                y, x = np.nonzero(painted)
                assert x1 <= x.min() <= x.max() <= x2
                assert y1 <= y.min() <= y.max() <= y2


@pytest.mark.parametrize("make, options", GENERATORS)
@pytest.mark.xfail(strict=True, reason="K-867")
def test_shape_below_resolution(make, options):
    with pytest.raises(ValueError) as error:
        make(1, image_size=8, shape_scale=(0.0001, 0.0001), random_state=3, **options)
    assert "8" in str(error.value) and "0.0001" in str(error.value)


@pytest.mark.parametrize("make", [make_shapes, make_shapes_shortcut])
@pytest.mark.xfail(strict=True, reason="K-867")
def test_impossible_clutter(make):
    with pytest.raises(ValueError, match="clutter_scale"):
        make(1, image_size=8, clutter=1, clutter_scale=(0.0001, 0.0001), random_state=0)


@pytest.mark.parametrize("make, options", [
    (make_shapes_detection, {"min_iou_avoid": 0.01}),
    (make_shapes_detection_occluded, {"max_iou": 0.01, "min_iou": 0}),
    (make_shapes_segmentation, {"overlap": False}),
])
def test_iou_can_still_skip_an_object(make, options):
    kw = dict(image_size=32, shape_scale=(0.6, 0.6), min_objects=2, max_objects=2,
              max_tries=1, noise_std=0, random_state=0, background="none")
    sample, = make(1, **kw, **options)
    assert sample["image"].any()
    if "boxes" in sample:
        assert len(sample["boxes"]) == 1
    else:
        assert len(np.unique(sample["image"])) == 2


@pytest.mark.parametrize("key, value", [("colors", "red"), ("shapes", "square")])
@pytest.mark.xfail(strict=True, reason="K-869")
def test_duplicate_attributes(key, value):
    with pytest.raises(ValueError, match=key):
        make_attribute_binding(1, **{key: (value, value)})


def test_grayscale_brightness_encodes_side():
    first, second = [
        make_attribute_binding(1, channels=1, colors=colors, noise_std=0, random_state=4)[0]
        for colors in (("red", "green"), ("blue", "yellow"))
    ]
    assert first["text_pos"] != second["text_pos"]
    np.testing.assert_array_equal(first["image"], second["image"])
    left, right = np.split(first["image"], 2, axis=-1)
    assert set(np.unique(left)) == {0.0, 0.9}
    assert set(np.unique(right)) == {0.0, 0.6}


# A fixed number of objects and a single shape consume no random bits in randint.
MOTION = [
    (make_bouncing_shapes, {"n_objects_range": (2, 2)}),
    (make_bouncing_shapes_tracking, {"n_objects": 2}),
]


@pytest.mark.parametrize("make, options", MOTION)
@pytest.mark.parametrize("side", [9, 14])
@pytest.mark.xfail(strict=True, reason="K-868")
def test_impossible_collision(make, options, side):
    # Even opposite corners leave less than a diameter between centers.
    with pytest.raises(ValueError, match="frame_size"):
        make(1, seq_len=2, frame_size=side, radius_range=(4, 4), shapes=("circle",), **options)


@pytest.mark.xfail(strict=True, reason="K-868")
def test_collisions_keep_full_boxes():
    kw = dict(seq_len=10, shapes=("circle",), radius_range=(8, 8), random_state=2)
    video, boxes, _, _ = make_bouncing_shapes_tracking(1, n_objects=5, **kw)
    frames, events = make_bouncing_shapes(1, n_objects_range=(5, 5), **kw)
    assert events[0, 0] == 1
    np.testing.assert_array_equal(frames, video)
    assert boxes.min() >= 0 and boxes.max() <= 63
    np.testing.assert_allclose(boxes[..., 2:] - boxes[..., :2], 16, atol=1e-12)


@pytest.mark.parametrize("make, options", MOTION)
@pytest.mark.parametrize("coincident", [True, False])
@pytest.mark.xfail(strict=True, reason="K-868")
def test_collision_positions_and_velocities(make, options, coincident, monkeypatch):
    # On a head-on hit at x=5 the objects exchange velocities. With one already
    # at the left wall the other must take the entire displacement instead.
    if coincident:
        initial = (4, 6)
        expected = [(3, 7), (2, 8)]
        speed = 1
    else:
        initial = (2, 5)
        expected = [(2, 6), (2, 6)]
        speed = 0

    class MotionRNG(np.random.RandomState):
        values = iter([2, initial[0], 8, 0, speed, 2, initial[1], 8, math.pi, speed])

        def uniform(self, *args, **kwargs):
            return next(self.values)

    monkeypatch.setitem(make.__globals__, "_get_rng", lambda seed: MotionRNG(0))
    frames, data, *_ = make(
        1, seq_len=3, frame_size=17, shapes=("circle",), radius_range=(2, 2),
        speed_range=(speed, speed), shuffle=False, **options,
    )
    if make is make_bouncing_shapes:
        np.testing.assert_array_equal(data, [[1, 0]])
    else:
        np.testing.assert_allclose(data[0, 1:, :, 0] + 2, expected)
    y, x = np.indices((17, 17))
    for image, centers in zip(frames[0, 1:, 0], expected, strict=True):
        disks = [(x - cx)**2 + (y - 8)**2 <= 4 for cx in centers]
        np.testing.assert_array_equal(image > 0, disks[0] | disks[1])


@pytest.mark.parametrize("sigma", [(0, 1), (1, np.nan), (1, np.inf)])
@pytest.mark.xfail(strict=True, reason="K-871")
def test_invalid_sigma(sigma):
    with pytest.raises(ValueError, match="sigma_range"):
        make_gaussian_blobs_segmentation(1, sigma_range=sigma)


def test_negative_sigma():
    with pytest.raises(ValueError, match="sigma_range"):
        make_gaussian_blobs_segmentation(1, sigma_range=(-1, 2))


@pytest.mark.parametrize("return_image", [True, False])
@pytest.mark.parametrize("sigma", [(1e-8, 1e-6), (1e-31, 1e-30)])
@pytest.mark.xfail(strict=True, reason="K-871")
def test_tiny_blobs(device, return_image, sigma):
    rng = np.random.RandomState(0)
    centers = rng.uniform(0, 15, (2, 3))
    widths = rng.uniform(*sigma, 3)
    y, x = np.indices((16, 16))
    distances = np.stack([
        np.hypot(y - cy, x - cx) / width
        for (cy, cx), width in zip(centers.T, widths, strict=True)
    ])
    sample, = make_gaussian_blobs_segmentation(
        1, image_size=16, n_blobs=3, sigma_range=sigma, noise_std=0, random_state=0,
        return_image=return_image, dtype=np.float32,
    )
    np.testing.assert_array_equal(host(sample["mask"]), distances.argmin(axis=0))
    assert ("image" in sample) == return_image
    if return_image:
        log_peak = -0.5 * distances.min(axis=0)**2
        expected = 0.15 + 0.85 * np.exp(log_peak - log_peak.max())
        assert sample["image"].dtype == np.float32
        np.testing.assert_array_equal(host(sample["image"])[0], expected.astype(np.float32))


@pytest.mark.xfail(strict=True, reason="K-871")
def test_tiny_blobs_float64():
    sample, = make_gaussian_blobs_segmentation(
        1, image_size=16, n_blobs=3, sigma_range=(1e-8, 1e-6), noise_std=0, random_state=0,
    )
    rng = np.random.RandomState(0)
    cy, cx = rng.uniform(0, 15, (2, 3))
    sigma = rng.uniform(1e-8, 1e-6, 3)
    y, x = np.indices((16, 16))
    distance = np.hypot(y[..., None] - cy, x[..., None] - cx) / sigma
    np.testing.assert_array_equal(sample["mask"], distance.argmin(axis=-1))
    assert sample["image"].max() == 1 and sample["image"].min() == 0.15


def test_blob_tie_goes_to_first():
    sample, = make_gaussian_blobs_segmentation(
        1, image_size=1, n_blobs=3, sigma_range=(1e-8, 1e-6), noise_std=0,
    )
    assert sample["mask"].item() == 0
    assert sample["image"].item() == pytest.approx(1)
