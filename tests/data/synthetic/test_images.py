"""Image and video generators: the label, mask, box and text are read back from the pixels.

Most cases have no noise and a black background, so a painted pixel belongs to a shape.
"""

import re
from collections import Counter

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic import (
    make_attribute_binding,
    make_bars_stripes,
    make_bouncing_shapes,
    make_bouncing_shapes_tracking,
    make_gaussian_blobs_segmentation,
    make_moving_mnist,
    make_procedural_textures,
    make_shapes,
    make_shapes_caption,
    make_shapes_detection,
    make_shapes_detection_occluded,
    make_shapes_segmentation,
    make_shapes_shortcut,
    make_voronoi_segmentation,
)
from tests.data.dataloader.checks import host
from tests.data.synthetic.checks import (
    bounce_path,
    box_iou,
    center_of,
    color_masks,
    color_name,
    extent_of,
    painted,
    shape_of,
    upright_mask,
)

pytestmark = pytest.mark.usefixtures("lunar")

SHAPES = ("circle", "square", "triangle")
PLAIN = {"background": "none", "noise_std": 0.0, "random_state": 0}
# The area of a shape divided by size^2: diameter, side, and a corner at 0.6 size from the center.
AREAS = {"circle": np.pi / 4, "square": 1.0, "triangle": 3 * 3**0.5 / 4 * 0.6**2}


# ===========================
# Classification of shapes
# ===========================
@pytest.mark.parametrize("rotation", [True, False])
@pytest.mark.parametrize(
    "make",
    [
        make_shapes,
        lambda *args, **options: make_shapes_shortcut(
            *args, watermark_intensity=(0.0, 0.0), **options
        ),
    ],
    ids=["shapes", "shortcut"],
)
def test_shape_matches_the_label(make, rotation):
    X, y = make(
        40, image_size=64, clutter=0, shape_scale=(0.45, 0.45), translate=0.1, rotation=rotation,
        **PLAIN,
    )
    assert set(y.tolist()) == {0, 1, 2}
    boxes = []
    for image, label in zip(X, y, strict=True):
        mask = painted(image)
        assert shape_of(mask) == SHAPES[label]
        assert mask.sum() == pytest.approx(AREAS[SHAPES[label]] * (0.45 * 64) ** 2, rel=0.06)
        assert len(np.unique(image[0, mask])) == 1 and 0.6 <= image.max() <= 1
        assert np.abs(center_of(mask) - 31.5).max() <= 0.1 * 64 + 0.6
        if label == 1:
            boxes.append(np.ptp(extent_of(mask)[[0, 2]]))
    # Only a turned square changes the width of its box.
    assert bool(max(boxes) - min(boxes) > 3) is rotation


@pytest.mark.parametrize(
    "make",
    [
        make_shapes,
        make_shapes_shortcut,
    ],
    ids=["shapes", "shortcut"],
)
def test_label_noise(make):
    """flip_y gives the wrong label to the given share of the images."""
    options = {"watermark_intensity": (0.0, 0.0)} if make is make_shapes_shortcut else {}
    X, y = make(
        60, image_size=64, clutter=0, shape_scale=(0.45, 0.45), translate=0.1, flip_y=0.25,
        **options, **PLAIN,
    )
    wrong = sum(
        shape_of(painted(image)) != SHAPES[label] for image, label in zip(X, y, strict=True)
    )
    assert wrong == 15


@pytest.mark.parametrize("make", [make_shapes, make_shapes_shortcut])
def test_clutter_background_and_noise(make):
    def draw(**options):
        if make is make_shapes_shortcut:
            options["watermark_intensity"] = (0.0, 0.0)
        return make(
            20, image_size=64, shape_scale=(0.2, 0.2), **{**PLAIN, "clutter": 0, **options}
        )[0]

    area = (draw() > 0).sum()
    assert (draw(clutter=5, clutter_scale=(0.2, 0.2)) > 0).sum() > 2 * area
    uniform = draw(background="uniform", bg_strength=(0.3, 0.3))
    assert (uniform.min(axis=(1, 2, 3)) == 0.3).all()
    texture = draw(background="lowfreq", bg_strength=(0.3, 0.3))
    assert (texture > 0).mean() > 0.8 and np.median(texture) < 0.3
    noise = draw(background="uniform", bg_strength=(0.5, 0.5), noise_std=0.1) - draw(
        background="uniform", bg_strength=(0.5, 0.5)
    )
    # The first image is the same in both, because the noise is drawn after its shape. The
    # shuffled order may move it, so only the median of all images is compared.
    deviations = np.abs(noise).reshape(20, -1)
    assert 0.05 < np.median(deviations) < 0.1


CORNERS = {
    "tl": (slice(0, 5), slice(0, 5)),
    "tr": (slice(0, 5), slice(-5, None)),
    "bl": (slice(-5, None), slice(0, 5)),
    "br": (slice(-5, None), slice(-5, None)),
}


@pytest.mark.parametrize("p_shortcut", [1.0, 0.7, 0.0])
def test_watermark_corner(p_shortcut):
    """The mark is in the corner of the class with p_shortcut, else in one of another class."""
    corners = ("br", "tl", "tr")
    X, y = make_shapes_shortcut(
        300, image_size=32, clutter=0, shape_scale=(0.2, 0.2), translate=0.0, watermark_size=5,
        watermark_intensity=(0.9, 0.9), watermark_corners=corners, p_shortcut=p_shortcut, **PLAIN,
    )
    hits = 0
    for image, label in zip(X, y, strict=True):
        marked = [name for name, at in CORNERS.items() if (image[0][at] == 0.9).all()]
        assert len(marked) == 1 and marked[0] in corners
        hits += marked[0] == corners[label]
    margin = 5 * (300 * p_shortcut * (1 - p_shortcut)) ** 0.5
    assert abs(hits - 300 * p_shortcut) <= margin


# ===========================
# Detection
# ===========================
DETECTION = {"min_objects": 1, "max_objects": 1, "channels": 3, **PLAIN}


@pytest.mark.parametrize("make", [make_shapes_detection, make_shapes_detection_occluded])
def test_box_of_one_shape(make):
    """The box holds every pixel of the shape, and it is not larger than needed."""
    seen = set()
    for sample in make(60, shape_scale=(0.3, 0.45), **DETECTION):
        mask = painted(sample["image"])
        shape = shape_of(mask)
        assert shape == SHAPES[sample["labels"][0]]
        seen.add(shape)
        x1, y1, x2, y2 = sample["boxes"][0]
        extent = extent_of(mask)
        gap = (extent - [x1, y1, x2, y2]) * [1, 1, -1, -1]
        assert gap.min() >= -1e-9
        # A corner with the angle a is 2 d tan(a / 2) wide at the distance d from its tip. The
        # row of pixels at d is sure to be hit when it is 1 wide, and the next row is up to 1
        # further. A circle is 1 wide almost at once.
        tip = {"circle": 0.02, "square": 0.5, "triangle": 0.5 * 3**0.5}[shape]
        assert gap.max() <= 1 + tip
    assert seen == set(SHAPES)


def _assert_visible_parts(sample, order):
    """Each shape shows its own color wherever no later shape in the order covers it."""
    image, size = sample["image"], sample["image"].shape[1]
    masks = [
        upright_mask(label, box, size)
        for label, box in zip(sample["labels"], sample["boxes"], strict=True)
    ]
    np.testing.assert_array_equal(painted(image), np.any(masks, axis=0))
    covered = np.zeros((size, size), dtype=bool)
    for k in reversed(order):
        visible = image[:, masks[k] & ~covered]
        assert visible.shape[1] == 0 or np.ptp(visible, axis=1).max() == 0
        covered |= masks[k]


def test_later_shapes_cover_earlier_ones_in_detection():
    samples = make_shapes_detection(
        20, rotation=False, shape_scale=(0.3, 0.45),
        **{**DETECTION, "min_objects": 4, "max_objects": 4},
    )
    for sample in samples:
        assert len(sample["labels"]) == 4
        _assert_visible_parts(sample, range(4))


def test_detection_boxes_in_a_crowd():
    """The union of the shapes drawn from the labels and boxes is exactly the painted area."""
    for make in (make_shapes_detection, make_shapes_detection_occluded):
        samples = make(20, rotation=False, **{**DETECTION, "min_objects": 3, "max_objects": 5})
        counts = {len(sample["labels"]) for sample in samples}
        assert max(counts) == 5
        for sample in samples:
            masks = [
                upright_mask(label, box, 64)
                for label, box in zip(sample["labels"], sample["boxes"], strict=True)
            ]
            np.testing.assert_array_equal(painted(sample["image"]), np.any(masks, axis=0))


@pytest.mark.parametrize("limit", [0.05, 0.3])
def test_detection_avoids_overlap(limit):
    options = {**DETECTION, "min_objects": 6, "max_objects": 6}
    samples = make_shapes_detection(20, min_iou_avoid=limit, **options)
    overlaps = [
        box_iou(a, b)
        for sample in samples
        for k, a in enumerate(sample["boxes"])
        for b in sample["boxes"][:k]
    ]
    assert max(overlaps) <= limit + 1e-9
    free = make_shapes_detection(20, **options)
    assert max(box_iou(s["boxes"][0], b) for s in free for b in s["boxes"][1:]) > 0.3


def test_occluded_shapes_overlap():
    """Every shape after the first overlaps an earlier one within [min_iou, max_iou]."""
    samples = make_shapes_detection_occluded(
        20, min_iou=0.2, max_iou=0.6, **{**DETECTION, "min_objects": 5, "max_objects": 5}
    )
    assert np.mean([len(sample["boxes"]) for sample in samples]) > 4
    for sample in samples:
        boxes = sample["boxes"]
        for k in range(1, len(boxes)):
            assert 0.2 - 1e-9 <= max(box_iou(boxes[k], b) for b in boxes[:k]) <= 0.6 + 1e-9


def test_occluded_shapes_have_one_color():
    """The drawing order is unknown: every color must fit in the shape of one of the boxes."""
    samples = make_shapes_detection_occluded(
        20, rotation=False, **{**DETECTION, "min_objects": 4, "max_objects": 6}
    )
    hidden = 0
    for sample in samples:
        masks = [
            upright_mask(label, box, 64)
            for label, box in zip(sample["labels"], sample["boxes"], strict=True)
        ]
        colors = color_masks(sample["image"])
        assert len(colors) <= len(masks)
        for visible in colors.values():
            fitting = [mask for mask in masks if not (visible & ~mask).any()]
            assert fitting
            hidden += visible.sum() < min(mask.sum() for mask in fitting)
    assert hidden > 0


# ===========================
# Segmentation
# ===========================
def test_segmentation_of_one_shape():
    seen = set()
    for sample in make_shapes_segmentation(40, shape_scale=(0.35, 0.5), **DETECTION):
        mask = sample["mask"]
        np.testing.assert_array_equal(mask > 0, painted(sample["image"]))
        (label,) = set(np.unique(mask)) - {0}
        assert shape_of(mask > 0) == SHAPES[label - 1]
        seen.add(label)
    assert seen == {1, 2, 3}


@pytest.mark.parametrize("scale", [(0.12, 0.32), (0.4, 0.6)], ids=["default", "large"])
def test_segmentation_colors_match_the_mask(scale):
    """Each color belongs to one class, and there are no more colors than shapes."""
    samples = make_shapes_segmentation(
        30, shape_scale=scale, **{**DETECTION, "min_objects": 4, "max_objects": 4}
    )
    for sample in samples:
        mask, colors = sample["mask"], color_masks(sample["image"])
        np.testing.assert_array_equal(mask > 0, painted(sample["image"]))
        assert len(colors) <= 4
        for part in colors.values():
            assert len(np.unique(mask[part])) == 1


def test_segmentation_without_overlap():
    """All shapes can be seen: as many colors and as many classes as were drawn."""
    samples = make_shapes_segmentation(
        20, image_size=128, overlap=False, shape_scale=(0.2, 0.2),
        **{**DETECTION, "min_objects": 3, "max_objects": 3},
    )
    whole = 0
    for sample in samples:
        colors = color_masks(sample["image"])
        areas = {k + 1: AREAS[name] * 25.6**2 for k, name in enumerate(SHAPES)}
        kinds = [np.unique(sample["mask"][part]).tolist() for part in colors.values()]
        if len(colors) == 3 and all(
            part.sum() == pytest.approx(areas[kind[0]], rel=0.15)
            for part, kind in zip(colors.values(), kinds, strict=True)
        ):
            whole += 1
            for part, (kind,) in zip(colors.values(), kinds, strict=True):
                assert shape_of(part) == SHAPES[kind - 1]
    # The boxes may still share 5%, so a few shapes touch.
    assert whole >= 15


def test_voronoi_regions():
    """Each pixel has the number of the nearest site, and each region has one color."""
    (sample,) = make_voronoi_segmentation(
        1, image_size=40, n_regions=6, channels=3, noise_std=0, random_state=3
    )
    # The sites are not returned. They are the first numbers drawn from the seed, y before x.
    sites = np.random.RandomState(3).uniform(0, 39, size=(2, 6))
    y, x = np.mgrid[:40, :40]
    distance = (y[..., None] - sites[0]) ** 2 + (x[..., None] - sites[1]) ** 2
    np.testing.assert_array_equal(sample["mask"], distance.argmin(axis=-1))
    colors = color_masks(sample["image"])
    regions = [np.unique(sample["mask"][part]).tolist() for part in colors.values()]
    assert sorted(regions) == [[k] for k in np.unique(sample["mask"])]


def test_voronoi_background():
    """The low-frequency texture can be seen inside a region."""
    options = {"n_samples": 1, "image_size": 40, "n_regions": 2, "noise_std": 0, "random_state": 3}
    (sample,) = make_voronoi_segmentation(background="lowfreq", **options)
    assert max(np.ptp(sample["image"][0][sample["mask"] == k]) for k in range(2)) > 0.01


def _recover_blobs(image, mask):
    """
    Read the center and sigma of every blob from the logarithm of its brightness.

    With g = log(score) = c - d^2 / (2 sigma^2), the second difference of g along x is
    -1 / sigma^2 and the central one is -(x - cx) / sigma^2.
    """
    scores = (image - 0.15) / 0.85
    blobs = {}
    for k in np.unique(mask):
        inner = mask == k
        inside = np.zeros_like(inner)
        inside[1:-1, 1:-1] = (
            inner[1:-1, 1:-1] & inner[:-2, 1:-1] & inner[2:, 1:-1]
            & inner[1:-1, :-2] & inner[1:-1, 2:]
        )
        y, x = np.unravel_index(np.argmax(np.where(inside, scores, 0)), mask.shape)
        assert inside[y, x]
        g = np.log(scores[y - 1 : y + 2, x - 1 : x + 2])
        variance = -1 / (g[1, 0] - 2 * g[1, 1] + g[1, 2])
        blobs[k] = (
            y + (g[2, 1] - g[0, 1]) / 2 * variance,
            x + (g[1, 2] - g[1, 0]) / 2 * variance,
            variance,
        )
    return blobs


@pytest.mark.parametrize(
    ("size", "sigma"),
    [(48, (6.0, 12.0)), (96, (1.0, 1.2))],
    ids=["wide", "narrow"],
)
def test_gaussian_blobs(size, sigma):
    """Each pixel belongs to the blob with the largest exp(-d^2 / (2 sigma^2))."""
    for sample in make_gaussian_blobs_segmentation(
        5, image_size=size, n_blobs=3, sigma_range=sigma, noise_std=0, random_state=0
    ):
        image, mask = sample["image"][0], sample["mask"]
        assert image.max() == pytest.approx(1) and image.min() >= 0.15
        y, x = np.mgrid[:size, :size]
        blobs = _recover_blobs(image, mask)
        assert all(sigma[0] - 1e-3 <= v**0.5 <= sigma[1] + 1e-3 for _, _, v in blobs.values())
        exponents = [((y - cy) ** 2 + (x - cx) ** 2) / v for cy, cx, v in blobs.values()]
        nearest = np.array(list(blobs))[np.argmin(exponents, axis=0)]
        # A pixel on the border of two blobs may go either way.
        ordered = np.sort(exponents, axis=0)
        clear = ordered[1] - ordered[0] > 1e-3 if len(blobs) > 1 else np.ones_like(mask, bool)
        np.testing.assert_array_equal(mask[clear], nearest[clear])


def test_gaussian_blob_colors():
    """The winning blob sets the RGB proportions, its Gaussian sets the brightness."""
    sample = make_gaussian_blobs_segmentation(
        1, image_size=16, n_blobs=3, channels=3, noise_std=0, random_state=4
    )[0]
    rng = np.random.RandomState(4)
    centers = rng.uniform(0, 15, (2, 3))
    sigma = rng.uniform(6, 20, 3)
    colors = rng.uniform(0.2, 1, (3, 3))
    y, x = np.indices((16, 16))
    scores = np.stack([
        np.exp(-0.5 * ((y - cy)**2 + (x - cx)**2) / width**2)
        for (cy, cx), width in zip(centers.T, sigma, strict=True)
    ])
    winners = scores.argmax(axis=0)
    intensity = scores.max(axis=0) / scores.max()
    expected = 0.15 + 0.85 * intensity[..., None] * colors[winners]
    np.testing.assert_array_equal(sample["mask"], winners)
    # The generator adds 1e-12 to the denominators for numerical stability.
    np.testing.assert_allclose(sample["image"].transpose(1, 2, 0), expected, atol=2e-12, rtol=0)


# ===========================
# Images with a text
# ===========================
def _describe(image):
    """Return {(color, shape): (mask, center)} of the shapes in a picture."""
    return {
        (color_name(color), shape_of(mask)): (mask, center_of(mask))
        for color, mask in color_masks(image).items()
    }


def test_caption_of_one_shape():
    samples = make_shapes_caption(
        40, n_objects_range=(1, 1), shape_scale=(0.35, 0.45), **PLAIN
    )
    seen = set()
    for sample in samples:
        ((color, shape),) = _describe(sample["image"])
        assert sample["text"] == f"a {color} {shape}"
        seen |= {color, shape}
    assert seen == {"red", "green", "blue", "yellow", *SHAPES}


def test_caption_of_two_shapes():
    """The place of the first shape relative to the second, along the larger difference."""
    pattern = r"a (\w+) (\w+) (left of|right of|above|below) a (\w+) (\w+)"
    size = 0.3 * 64
    relations = Counter()
    for sample in make_shapes_caption(
        150, n_objects_range=(2, 2), shape_scale=(0.3, 0.3), **PLAIN
    ):
        colors = {color_name(c): mask for c, mask in color_masks(sample["image"]).items()}
        if sample["text"].startswith("two"):
            color, shape = re.fullmatch(r"two (\w+) (\w+)s", sample["text"]).groups()
            assert set(colors) == {color}
            area = colors[color].sum() / (AREAS[shape] * size**2)
            assert 0.9 < area < 2.1
            relations["two"] += 1
            continue
        color_a, shape_a, relation, color_b, shape_b = re.fullmatch(
            pattern, sample["text"]
        ).groups()
        assert set(colors) == {color_a, color_b}
        if color_a == color_b:
            continue
        a, b = colors[color_a], colors[color_b]
        if a.sum() < 0.92 * AREAS[shape_a] * size**2:
            continue  # partly covered, so the pixels do not show its center
        assert shape_of(a) == shape_a and shape_of(b) == shape_b
        dx, dy = center_of(a) - center_of(b)
        if abs(abs(dx) - abs(dy)) < 1:
            continue
        horizontal = "left of" if dx < 0 else "right of"
        vertical = "above" if dy < 0 else "below"
        assert relation == (horizontal if abs(dx) > abs(dy) else vertical)
        relations[relation] += 1
    assert set(relations) == {"two", "left of", "right of", "above", "below"}
    assert sum(relations.values()) > 60


@pytest.mark.parametrize("positions", [True, False])
@pytest.mark.parametrize(
    "shapes",
    [("square", "circle"), ("circle", "triangle", "square")],
    ids=len,
)
def test_attribute_binding(shapes, positions):
    colors = ("red", "blue", "yellow", "white", "cyan", "magenta", "green")
    samples = make_attribute_binding(
        60, image_size=96, shapes=shapes, colors=colors, include_positions=positions, noise_std=0,
        random_state=0,
    )
    seen = set()
    for sample in samples:
        objects = _describe(sample["image"])
        assert len(objects) == 2
        (c1, s1), (c2, s2) = sorted(objects, key=lambda key: objects[key][1][0])
        assert s1 != s2 and c1 != c2
        left, right = (" on the left", " on the right") if positions else ("", "")
        assert sample["text_pos"] == f"a {c1} {s1}{left} and a {c2} {s2}{right}"
        assert sample["text_neg"] == f"a {c2} {s1}{left} and a {c1} {s2}{right}"
        seen |= {c1, c2, s1, s2}
    assert seen == {*colors, *shapes}


def test_attribute_binding_unknown_color():
    """A text must not name a color that the image does not have."""
    with pytest.raises(ValueError, match="purple"):
        make_attribute_binding(5, image_size=16, colors=("purple", "green"))


# ===========================
# Stripes and textures
# ===========================
STRIPES = {
    "image_size": 64,
    "noise_std": 0.0,
    "invert_prob": 0.0,
    "bg_range": (0.1, 0.1),
    "contrast_range": (0.8, 0.8),
    "random_state": 0,
}
# The step (dy, dx) along a stripe. The main diagonal goes from the top left corner down.
ALONG = {"h": (0, 1), "v": (1, 0), "d": (1, 1), "ad": (1, -1)}


def _constant_along(image, step):
    dy, dx = step
    a = image[: image.shape[0] - dy, max(0, -dx) : image.shape[1] - max(0, dx)]
    b = image[dy:, max(0, dx) : image.shape[1] - max(0, -dx)]
    return np.array_equal(a, b)


@pytest.mark.parametrize("orientations", [("h", "v"), ("v", "d", "ad")], ids=len)
def test_stripes_direction(orientations):
    X, y = make_bars_stripes(40, orientations=orientations, **STRIPES)
    assert set(np.unique(X)) == {0.1, 0.8}
    for image, label in zip(X[:, 0], y, strict=True):
        constant = {name for name in ALONG if _constant_along(image, ALONG[name])}
        assert constant == {orientations[label]}
    assert set(y.tolist()) == set(range(len(orientations)))


def test_stripes_number_and_thickness():
    X, y = make_bars_stripes(
        40, orientations=("h", "v"), freq_range=(4, 4), thickness_range=(0.25, 0.25), **STRIPES
    )
    for image, label in zip(X[:, 0], y, strict=True):
        bright = (image[:, 0] if label == 0 else image[0]) == 0.8
        # Four periods, and the phase can cut one stripe into two.
        assert np.count_nonzero(np.diff(bright.astype(int)) == 1) + bright[0] in (4, 5)
        assert bright.mean() == pytest.approx(0.25, abs=0.08)


def test_stripes_options():
    inverted, _ = make_bars_stripes(10, **{**STRIPES, "invert_prob": 1.0})
    np.testing.assert_allclose(np.unique(inverted), [0.2, 0.9], atol=1e-12)
    plain, _ = make_bars_stripes(1, **STRIPES)
    noisy, _ = make_bars_stripes(1, **{**STRIPES, "noise_std": 0.02})
    assert (noisy - plain).std() == pytest.approx(0.02, rel=5 / (2 * 64 * 64) ** 0.5)
    # The mean of the 3x3 window, where the edge pixels are repeated outside the image.
    blurred, _ = make_bars_stripes(1, blur_strength=0.5, **STRIPES)
    padded = np.pad(plain[0, 0], 1, mode="edge")
    mean = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).mean(axis=(2, 3))
    np.testing.assert_allclose(blurred[0, 0], 0.5 * plain[0, 0] + 0.5 * mean, atol=1e-12)


TEXTURE = {
    "mix_prob": 0.0,
    "noise_std": 0.0,
    "contrast_jitter": (1.0, 1.0),
    "brightness_jitter": (0.0, 0.0),
    "random_state": 0,
}


def _texture_kind(image):
    if len(np.unique(image)) > 2:
        # A power of a linear function grows along each row in one direction.
        steps = np.diff(image, axis=1)
        return "gradient" if (steps >= 0).all() or (steps <= 0).all() else "blobs"
    # Two rows of a checkerboard are equal or opposite, and both kinds appear.
    same = (image == image[0]).all(axis=1)
    opposite = (image == 1 - image[0]).all(axis=1)
    varied = np.ptp(image[0]) > 0
    return "checkerboard" if varied and opposite.any() and (same | opposite).all() else "stripes"


def test_texture_labels():
    modes = ("stripes", "blobs", "gradient", "checkerboard")
    X, y = make_procedural_textures(60, modes=modes, return_labels=True, **TEXTURE)
    for image, label in zip(X[:, 0], y, strict=True):
        assert _texture_kind(image) == modes[label]
        assert image.min() < 0.01 and image.max() > 0.99
    assert set(y.tolist()) == {0, 1, 2, 3}


def test_texture_weights():
    _, y = make_procedural_textures(
        800, image_size=8, mode_weights=[1, 0, 2, 1], return_labels=True, **TEXTURE
    )
    shares = np.array([0.25, 0, 0.5, 0.25])
    margin = 5 * (800 * shares * (1 - shares)) ** 0.5
    assert (np.abs(np.bincount(y, minlength=4) - 800 * shares) <= margin).all()


def test_texture_jitter():
    options = {**TEXTURE, "contrast_jitter": (0.5, 0.5), "brightness_jitter": (0.1, 0.1)}
    X = make_procedural_textures(10, modes=("checkerboard",), **options)
    np.testing.assert_allclose(np.unique(X), [0.1, 0.6], atol=1e-12)


# ===========================
# Moving shapes
# ===========================
TRACKING = {"frame_size": 48, "radius_range": (6, 6), "random_state": 0}


def _centers(boxes):
    return (boxes[..., :2] + boxes[..., 2:]) / 2


def test_tracking_equation_of_motion():
    """One circle moves by v per frame and turns back at the walls r and size - 1 - r."""
    video, boxes, track_ids, visible = make_bouncing_shapes_tracking(
        10, seq_len=60, n_objects=1, shapes=("circle",), speed_range=(2, 3), **TRACKING
    )
    np.testing.assert_array_equal(track_ids, [0])
    assert (visible == 1).all()
    bounces = 0
    for frames, path in zip(video, _centers(boxes[:, :, 0]), strict=True):
        speeds = []
        for axis in range(2):
            # A step that ends at a wall is shorter, so the longest step is the speed.
            speed = np.abs(np.diff(path[:, axis])).max()
            paths = [bounce_path(path[0, axis], v, 6, 41, 60) for v in (speed, -speed)]
            assert any(np.allclose(path[:, axis], p, rtol=0, atol=1e-9) for p in paths)
            speeds.append(speed)
            bounces += np.isin(path[:, axis], (6, 41)).sum()
        assert 2 <= np.hypot(*speeds) <= 3
        for image, center in zip(frames, path, strict=True):
            np.testing.assert_allclose(center_of(painted(image)), center, atol=0.35)
    assert bounces > 10


@pytest.mark.parametrize(
    "shape",
    [
        "circle",
        "square",
        "triangle",
    ],
)
def test_tracking_shape_and_box(shape):
    """The box holds the visible pixels of the object and is not larger than needed."""
    video, boxes, _, _ = make_bouncing_shapes_tracking(
        8, seq_len=5, n_objects=1, shapes=(shape,), frame_size=64, radius_range=(14, 16),
        random_state=0,
    )
    for frames, track in zip(video, boxes[:, :, 0], strict=True):
        for image, box in zip(frames, track, strict=True):
            mask = painted(image)
            assert shape_of(mask) == shape
            gap = (extent_of(mask) - box) * [1, 1, -1, -1]
            assert -1e-9 <= gap.min()
            assert gap.max() <= (1.9 if shape == "triangle" else 1.05)


def test_tracking_unknown_shape():
    with pytest.raises(ValueError, match="star"):
        make_bouncing_shapes_tracking(2, seq_len=2, shapes=("star",), frame_size=32)


def test_tracking_keeps_the_numbers():
    """Box k shows the same object in every frame: its size and color stay, its path is smooth."""
    video, boxes, track_ids, _ = make_bouncing_shapes_tracking(
        12, seq_len=25, frame_size=96, n_objects=3, channels=3, shapes=("circle",),
        radius_range=(5, 10), speed_range=(1, 2), random_state=0,
    )
    np.testing.assert_array_equal(track_ids, [0, 1, 2])
    size = boxes[..., 2:] - boxes[..., :2]
    assert np.median(np.ptp(size, axis=1)) < 1e-9
    # Energy moves between objects, so one of them is at most sqrt(3) * 2 fast, and a push
    # apart moves it by at most that much more.
    steps = np.linalg.norm(np.diff(_centers(boxes), axis=1), axis=-1)
    assert np.quantile(steps, 0.95) <= 3**0.5 * 2
    checked = 0
    for frames, tracks in zip(video, boxes, strict=True):
        centers = _centers(tracks)
        for k in range(3):
            colors = set()
            for t in range(25):
                x, y = np.rint(centers[t, k]).astype(int)
                others = [j for j in range(3) if j != k]
                distance = np.linalg.norm(centers[t, others] - centers[t, k], axis=1)
                if distance.min() > 12:
                    colors.add(tuple(frames[t, :, y, x]))
                    checked += 1
            assert len(colors) <= 1
    assert checked > 500


def test_tracking_elastic_collision():
    """Two equal masses exchange the velocities along the line of the centers."""
    _, boxes, _, _ = make_bouncing_shapes_tracking(
        40, seq_len=40, n_objects=2, shapes=("circle",), speed_range=(1, 2), **TRACKING
    )
    found = 0
    for path in _centers(boxes):
        distance = np.linalg.norm(path[:, 0] - path[:, 1], axis=-1)
        for t in range(1, 38):
            window = path[t - 1 : t + 3]
            free = (window > 6 + 1e-6).all() and (window < 41 - 1e-6).all()
            before = path[t] - path[t - 1]
            after = path[t + 2] - path[t + 1]
            reached = path[t] + before
            # The first contact: apart in the frames t - 1 and t, overlapping after the step.
            apart = min(distance[t - 1], distance[t]) > 12 + 1e-6
            if not (free and apart and np.linalg.norm(reached[0] - reached[1]) < 12):
                continue
            normal = reached[1] - reached[0]
            normal /= np.linalg.norm(normal)
            # The circles are pushed apart by the same distance until they just touch.
            push = (12 - np.linalg.norm(reached[1] - reached[0])) / 2
            touching = reached + np.outer([-push, push], normal)
            np.testing.assert_allclose(path[t + 1], touching, atol=1e-9)
            along = before @ normal
            expected = before + np.outer(along[::-1] - along, normal)
            np.testing.assert_allclose(after, expected, atol=1e-9)
            found += 1
    assert found >= 5


BOUNCING = {"frame_size": 48, "radius_range": (6, 6), "random_state": 0}


@pytest.mark.parametrize("shape", ["circle", "square", "triangle"])
def test_bouncing_shape(shape):
    """One object: its shape, constant speed between the walls and no events."""
    video, events = make_bouncing_shapes(
        6, seq_len=30, n_objects_range=(1, 1), shapes=(shape,), speed_range=(2, 2),
        **{**BOUNCING, "frame_size": 64, "radius_range": (14, 14)},
    )
    assert not events.any()
    ratio = {"circle": np.pi, "square": 2.0, "triangle": 3 * 3**0.5 / 4}[shape]
    for frames in video[:, :, 0]:
        masks = frames > 0
        assert all(shape_of(mask) == shape for mask in masks)
        assert masks.sum(axis=(1, 2)).mean() == pytest.approx(ratio * 14**2, rel=0.06)
        path = np.array([center_of(mask) for mask in masks])
        steps = np.abs(np.diff(path, axis=0))
        # Steps that touch a wall are shorter, the others all have the length 2.
        assert np.median(np.hypot(*steps.T)) == pytest.approx(2, abs=0.35)
        assert path.min() > 13 and path.max() < 50


def test_bouncing_events():
    """events[t] = 1 if the circles touch in the frame t + 1, right after the step."""
    video, events = make_bouncing_shapes(
        40, seq_len=20, n_objects_range=(2, 2), shapes=("circle",), channels=3, **BOUNCING
    )
    assert events.shape == (40, 19) and set(np.unique(events)) == {0, 1}
    seen = {0: 0, 1: 0}
    for frames, row in zip(video, events, strict=True):
        for image, event in zip(frames[1:], row, strict=True):
            masks = list(color_masks(image).values())
            if len(masks) != 2 or min(mask.sum() for mask in masks) < 105:
                continue  # one color, or one circle partly behind the other
            distance = np.linalg.norm(center_of(masks[0]) - center_of(masks[1]))
            assert distance < 12.6 if event else distance > 11.4
            seen[int(event)] += 1
    assert seen[0] > 100 and seen[1] > 10


def test_bouncing_merge():
    """The first contact joins two circles into one with the radius 6 * merge_growth."""
    video, events = make_bouncing_shapes(
        30, seq_len=30, n_objects_range=(2, 2), shapes=("circle",), merge_prob=1.0,
        merge_growth=1.5, **BOUNCING,
    )
    assert set(np.unique(events)) == {0, 2}
    assert ((events == 2).sum(axis=1) <= 1).all()
    for frames, row in zip(video[:, :, 0], events, strict=True):
        for t in np.flatnonzero(row):
            # A merged circle can reach over the edge until the next step.
            for mask in frames[t + 2 :] > 0:
                assert shape_of(mask) == "circle"
                assert mask.sum() == pytest.approx(np.pi * 81, rel=0.05)


def test_bouncing_next_frame_pairs():
    options = {"n_objects_range": (2, 2), "shapes": ("circle",), **BOUNCING}
    video, X, Y, events = make_bouncing_shapes(
        4, seq_len=6, return_next_frame_pairs=True, **options
    )
    np.testing.assert_array_equal(X, video[:, :-1])
    np.testing.assert_array_equal(Y, video[:, 1:])
    same, same_events = make_bouncing_shapes(4, seq_len=6, **options)
    np.testing.assert_array_equal(video, same)
    np.testing.assert_array_equal(events, same_events)


def test_bouncing_background_and_noise():
    options = {"n_objects_range": (1, 1), "shapes": ("circle",), **BOUNCING, "background": 0.4}
    video = make_bouncing_shapes(2, seq_len=3, return_events=False, **options)
    assert video.min() == 0.4 and np.median(video) == 0.4
    noisy = make_bouncing_shapes(2, seq_len=3, return_events=False, noise_std=0.05, **options)
    corner = noisy[:, :, 0, 24] - video[:, :, 0, 24]
    assert np.median(np.abs(corner)) == pytest.approx(0.6745 * 0.05, rel=0.3)


# ===========================
# Moving digits
# ===========================
def _sprite():
    """A digit with a different value in each pixel, the largest one in the corner."""
    return (np.arange(20, 0, -1.0) / 20).reshape(1, 5, 4)


def _positions(frames):
    flat = frames.reshape(len(frames), -1).argmax(axis=1)
    return np.stack(np.unravel_index(flat, frames.shape[-2:]), axis=1)


@pytest.mark.parametrize("bounce", [True, False])
def test_moving_digit(bounce):
    video = make_moving_mnist(
        _sprite(), 12, seq_len=25, frame_size=16, n_digits=1, velocity_range=(2, 3),
        bounce=bounce, random_state=0,
    )
    speeds = set()
    for frames in video[:, :, 0]:
        path = _positions(frames)
        for axis, limit in enumerate((16 - 5, 16 - 4)):
            fits = []
            for v in (-3, -2, 2, 3):
                if bounce:
                    expected = bounce_path(path[0, axis], v, 0, limit, 25)
                else:
                    expected = (path[0, axis] + v * np.arange(25)) % (limit + 1)
                if np.array_equal(path[:, axis], expected):
                    fits.append(v)
            assert len(fits) == 1
            speeds.add(fits[0])
        for image, (y, x) in zip(frames, path, strict=True):
            np.testing.assert_array_equal(image[y : y + 5, x : x + 4], _sprite()[0])
            assert np.count_nonzero(image) == 20
    assert speeds == {-3, -2, 2, 3}


def test_moving_digits_overlap():
    """The digit fills the frame, so all three copies lie on each other."""
    digits = np.full((1, 6, 6), 0.4)
    digits[0, 0, 0] = 0.3
    options = {"n_sequences": 2, "seq_len": 3, "frame_size": 6, "n_digits": 3, "random_state": 0}
    largest = make_moving_mnist(digits, **options)
    np.testing.assert_allclose(largest, np.broadcast_to(digits, largest.shape))
    added = make_moving_mnist(digits, compose="sum", **options)
    # 3 * 0.4 is clipped to 1.
    np.testing.assert_allclose(
        added, np.broadcast_to(np.minimum(3 * digits, 1), added.shape), atol=1e-12
    )


def test_moving_digits_input():
    """(N, H, W), (N, 1, H, W) and uint8 give the same video, and the input is not changed."""
    digits = np.random.RandomState(0).randint(0, 256, (3, 5, 4)).astype(np.uint8)
    digits[0, 0, 0] = 255
    before = digits.copy()
    options = {"n_sequences": 4, "seq_len": 3, "frame_size": 12, "random_state": 0}
    video = make_moving_mnist(digits, **options)
    np.testing.assert_array_equal(digits, before)
    assert set(np.unique(video)) <= {0, *(np.unique(digits) / 255)}
    for same in (digits[:, None], digits / 255):
        np.testing.assert_allclose(make_moving_mnist(same, **options), video, atol=1e-12)


@pytest.mark.gpu
def test_moving_digits_already_on_gpu(gpu):
    """Digits from either device give the same video on the active device."""
    backend.use_gpu()
    options = {"n_sequences": 2, "seq_len": 3, "frame_size": 12, "random_state": 0}
    video = make_moving_mnist(gpu.asarray(_sprite()), **options)
    assert isinstance(video, gpu.ndarray)
    np.testing.assert_array_equal(host(video), host(make_moving_mnist(_sprite(), **options)))


def test_moving_digits_pairs_and_noise():
    video, X, Y = make_moving_mnist(
        _sprite(), 3, seq_len=5, frame_size=12, return_next_frame_pairs=True, random_state=0
    )
    np.testing.assert_array_equal(X, video[:, :-1])
    np.testing.assert_array_equal(Y, video[:, 1:])
    gray = np.full((1, 12, 12), 0.5)
    noisy = make_moving_mnist(
        gray, 3, seq_len=5, frame_size=12, n_digits=1, noise_std=0.05, random_state=0
    )
    assert (noisy - 0.5).std() == pytest.approx(0.05, rel=5 / (2 * noisy.size) ** 0.5)
