"""Image transforms: one table for the common contract, then a reference for each family."""

import inspect
from typing import NamedTuple

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data import augmentation
from lunarlearn.data.augmentation import (
    CenterCrop,
    ColorJitter,
    Cutout,
    ElasticTransform,
    FakeJPEGArtifacts,
    FiveCrop,
    GammaCorrection,
    GaussianBlur,
    GaussianNoise,
    GridMask,
    HistogramEqualize,
    Invert,
    MotionBlur,
    Normalize,
    Posterize,
    RandomAffine,
    RandomChannelDropout,
    RandomCropPadResize,
    RandomErasing,
    RandomGrayscale,
    RandomHorizontalFlip,
    RandomPerspective,
    RandomRotation,
    RandomShear,
    RandomTranslate,
    RandomVerticalFlip,
    RandomZoom,
    SaltPepperNoise,
    Solarize,
    TenCrop,
    cutmix_batch,
    mixup_batch,
)
from tests.data.augmentation.checks import (
    around_center,
    assert_both_ends,
    assert_image,
    coordinates,
    gaussian_kernel,
    image,
    matches,
    scaled,
    torch_blur,
    torch_warp,
)
from tests.data.dataloader.checks import host, int64

SIZE = (12, 16)
FLOATS = (np.float32, np.float64)


# ===========================
# Common contract
# ===========================
class Case(NamedTuple):
    """Arguments with a visible effect, and the ones that switch the transform off."""

    on: dict
    off: dict | None = None
    size: tuple = SIZE
    crops: int = 0


CASES = {
    "RandomCropPadResize": Case({"out_size": SIZE, "pad": 3}, {"out_size": SIZE, "p": 0}),
    "RandomHorizontalFlip": Case({"p": 1}, {"p": 0}),
    "RandomVerticalFlip": Case({"p": 1}, {"p": 0}),
    "RandomRotation": Case({"degrees": 40}, {"degrees": 0}),
    "RandomTranslate": Case({"max_shift": 4}, {"max_shift": 0}),
    "RandomShear": Case({"shear_deg": 20}, {"shear_deg": 0}),
    "RandomAffine": Case(
        {"degrees": 30, "translate": 0.2, "scale": (0.7, 1.3), "shear_deg": 15},
        {"degrees": 0, "translate": 0, "scale": (1, 1), "shear_deg": 0},
    ),
    "RandomZoom": Case({"scale": (0.6, 1.4)}, {"scale": (1, 1)}),
    "RandomPerspective": Case({"p": 1}, {"p": 0}),
    "CenterCrop": Case({"size": (6, 10)}, size=(6, 10)),
    "FiveCrop": Case({"size": (6, 10)}, size=(6, 10), crops=5),
    "TenCrop": Case({"size": (6, 10)}, size=(6, 10), crops=10),
    "ColorJitter": Case(
        {"brightness": 0.2, "contrast": 0.3, "saturation": 0.4, "hue": 0.2},
        {"brightness": 0.2, "contrast": 0.3, "saturation": 0.4, "hue": 0.2, "p": 0},
    ),
    "GammaCorrection": Case({"gamma": (0.5, 2), "p": 1}, {"p": 0}),
    "RandomGrayscale": Case({"p": 1}, {"p": 0}),
    "Invert": Case({"p": 1}, {"p": 0}),
    "Solarize": Case({"p": 1}, {"p": 0}),
    "Posterize": Case({"bits": 2, "p": 1}, {"p": 0}),
    "HistogramEqualize": Case({"p": 1}, {"p": 0}),
    "GaussianNoise": Case({"p": 1}, {"p": 0}),
    "SaltPepperNoise": Case({"amount": 0.3, "p": 1}, {"p": 0}),
    "GaussianBlur": Case({"p": 1}, {"p": 0}),
    "MotionBlur": Case({"p": 1}, {"p": 0}),
    "FakeJPEGArtifacts": Case({"p": 1}, {"p": 0}),
    "RandomErasing": Case({"p": 1}, {"p": 0}),
    "Cutout": Case({"p": 1}, {"p": 0}),
    "GridMask": Case({"d": (4, 8), "p": 1}, {"p": 0}),
    "ElasticTransform": Case({"p": 1}, {"p": 0}),
    "RandomDistortion": Case({"p": 1}, {"p": 0}),
    "Normalize": Case({"mean": [0.4], "std": [0.2]}),
    "RandomChannelDropout": Case({"p": 1}, {"p": 0}),
}

# Transforms with nothing to draw: every seed gives the same image.
FIXED = {
    "RandomHorizontalFlip", "RandomVerticalFlip", "CenterCrop", "FiveCrop", "TenCrop",
    "RandomGrayscale", "Invert", "Solarize", "Posterize", "HistogramEqualize", "Normalize",
}
FLIPS = {"RandomHorizontalFlip", "RandomVerticalFlip"}
SWITCHED_OFF = [name for name, case in CASES.items() if case.off is not None]


def _make(name, options):
    return getattr(augmentation, name)(**options)


def _run(name, img, *, on=True, seed=3):
    """Apply a transform from the table and return its images as a list."""
    case = CASES[name]
    transform = _make(name, case.on if on else case.off)
    backend.set_seed(seed)
    out = transform(img)
    if not case.crops:
        return [out]
    assert isinstance(out, list) and len(out) == case.crops
    return out


def test_table_has_every_public_image_transform():
    public = {
        name for name in augmentation.__all__
        if inspect.isclass(cls := getattr(augmentation, name))
        and cls.__module__.endswith("augmentation.image")
    }
    assert public == set(CASES)


@pytest.mark.parametrize("dtype", [np.uint8, *FLOATS])
@pytest.mark.parametrize("name", CASES)
def test_result_and_input(device, name, dtype):
    """
    An image of any accepted dtype gives the result of the same image in the backend dtype.

    For uint8 this is the image divided by 255. The input keeps its values and dtype.
    """
    for channels in (1, 3):
        original = image(channels, *SIZE, dtype=dtype)
        img = backend.xp.asarray(original)
        actual = _run(name, img)
        np.testing.assert_array_equal(host(img), original)
        assert img.dtype == dtype
        expected = _run(name, backend.xp.asarray(scaled(original), dtype=backend.DTYPE))
        for a, b in zip(actual, expected, strict=True):
            assert a.shape == (channels, *CASES[name].size)
            assert_image(a, host(b), device=device)


@pytest.mark.parametrize("dtype", [np.uint8, *FLOATS])
@pytest.mark.parametrize("name", SWITCHED_OFF)
def test_switched_off_transform_only_converts(device, name, dtype):
    for channels in (1, 3):
        img = image(channels, *SIZE, dtype=dtype)
        (out,) = _run(name, backend.xp.asarray(img), on=False)
        assert_image(out, scaled(img), device=device)


@pytest.mark.parametrize("name", CASES)
def test_other_integer_images_are_rejected(lunar, name):
    for dtype in (bool, np.int8, np.int32, np.int64):
        img = image(dtype=np.uint8).astype(dtype)
        for on in (True, False) if CASES[name].off else (True,):
            with pytest.raises(ValueError, match=np.dtype(dtype).name):
                _run(name, img, on=on)


@pytest.mark.parametrize("name", CASES)
def test_set_seed_repeats_the_result(device, name):
    img = backend.xp.asarray(image(), dtype=backend.DTYPE)
    first, second = _run(name, img), _run(name, img)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(host(a), host(b))
    others = [_run(name, img, seed=seed)[0] for seed in range(4, 10)]
    changed = any(not np.array_equal(host(first[0]), host(other)) for other in others)
    assert changed == (name not in FIXED)


@pytest.mark.parametrize("name", [name for name in SWITCHED_OFF if "p" in CASES[name].off])
def test_p_is_the_probability_of_the_change(lunar, draws, name):
    """With 0.25 drawn, p = 0.2 must leave the image and p = 0.3 must change it."""
    img = image()
    draws(0.25)
    options = CASES[name].on
    assert_image(_make(name, {**options, "p": 0.2})(img), img)
    assert not matches(_make(name, {**options, "p": 0.3})(img), img, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("name", CASES)
def test_same_values_on_both_devices(lunar, gpu, name):
    """The parameters are drawn on the host, so a seed gives one image on CPU and GPU."""
    backend.set_dtype("float32")
    for seed, channels in enumerate((1, 3, 1, 3)):
        img = image(channels, dtype=np.float32)
        backend.use_cpu()
        expected = _run(name, img, seed=seed)
        backend.use_gpu(warmup=False)
        for a, b in zip(_run(name, gpu.asarray(img), seed=seed), expected, strict=True):
            assert_image(a, b, device="gpu", atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(("name", "active"), [
    pytest.param(name, active, id=f"{name}-{active}_active")
    for name in CASES for active in ("cpu", "gpu")
])
def test_result_stays_on_the_device_of_the_input(lunar, gpu, name, active):
    """The active device is the other one, and the result is the same as without the switch."""
    backend.set_dtype("float32")
    img = image(dtype=np.float32)
    expected = _run(name, img)
    expected_off = _run(name, img, on=False) if CASES[name].off else []
    if active == "gpu":
        backend.use_gpu(warmup=False)
    else:
        img = gpu.asarray(img)
    actual = _run(name, img)
    if CASES[name].off:
        actual += _run(name, img, on=False)
    place = "cpu" if active == "gpu" else "gpu"
    for a, b in zip(actual, expected + expected_off, strict=True):
        assert_image(a, b, device=place, atol=1e-4)


@pytest.mark.parametrize("name", CASES)
def test_nan_passes_through(device, name):
    """HistogramEqualize turns values into indices, where NaN has no meaning."""
    img = image()
    img[1, 6, 8] = np.nan
    img = backend.xp.asarray(img, dtype=backend.DTYPE)
    if name == "HistogramEqualize":
        with pytest.raises(ValueError, match="(?i)nan"):
            _run(name, img)
        return
    for out in _run(name, img):
        assert out.shape == (3, *CASES[name].size)


@pytest.mark.parametrize("name", [
    "RandomHorizontalFlip", "GammaCorrection", "Invert", "Solarize", "Posterize",
    "GaussianNoise", "Normalize",
])
def test_nan_stays_in_its_pixel(lunar, name):
    img = image()
    img[1, 6, 8] = np.nan
    expected = np.isnan(img[:, :, ::-1] if name in FLIPS else img)
    np.testing.assert_array_equal(np.isnan(_run(name, img)[0]), expected)


@pytest.mark.parametrize("name", [name for name in CASES if name != "Normalize"])
def test_values_stay_between_0_and_1(lunar, name):
    img = np.round(image())  # only 0 and 1, the ends of the range
    for seed in range(5):
        for out in _run(name, img, seed=seed):
            assert out.min() >= -1e-12 and out.max() <= 1 + 1e-12


@pytest.mark.parametrize("name", [
    name for name, case in CASES.items() if case.size == SIZE and name != "RandomCropPadResize"
])
def test_images_with_one_row_or_pixel(lunar, name):
    for size in ((1, 1), (1, 9), (9, 1)):
        (out,) = _run(name, image(3, *size))
        assert out.shape == (3, *size)
        assert np.isfinite(out).all()


@pytest.mark.parametrize(("make", "name"), [
    (lambda: Posterize(bits=0), "bits"),
    (lambda: GaussianBlur(sigma=(0, 1)), "sigma"),
], ids=["Posterize", "GaussianBlur"])
def test_arguments_that_divide_by_zero(lunar, make, name):
    """No level above 0 and a kernel of width 0 both give an image of NaN."""
    with pytest.raises(ValueError, match=name):
        make()


@pytest.mark.parametrize(("make", "name"), [
    (lambda: RandomZoom(scale=(0, 1)), "scale"),
    (lambda: RandomAffine(scale=(-1, 1)), "scale"),
    (lambda: ElasticTransform(sigma=0), "sigma"),
    (lambda: FakeJPEGArtifacts(block=0), "block"),
    (lambda: FakeJPEGArtifacts(q=(0, 8)), "q"),
], ids=["RandomZoom", "RandomAffine", "ElasticTransform", "JPEG-block", "JPEG-q"])
def test_other_arguments_that_divide_by_zero(lunar, make, name):
    with pytest.raises(ValueError, match=rf"^{name} must"):
        make()


SAMPLING = [
    (name, option) for name in CASES for option in ("mode", "padding")
    if option in inspect.signature(getattr(augmentation, name)).parameters
]


@pytest.mark.xfail(strict=True, reason="K-830")
@pytest.mark.parametrize(("name", "option"), SAMPLING)
def test_unknown_sampling(lunar, name, option):
    """A misspelled name must not become another method without a word."""
    allowed = {"mode": "bilinear.*nearest", "padding": "zeros.*border"}[option]
    for value in ("bicubic", "reflection", None):
        with pytest.raises(ValueError, match=f"^{option} must.*{allowed}.*{value}"):
            _make(name, {**CASES[name].on, option: value})
    for value in ("nearest", "bilinear") if option == "mode" else ("zeros", "border"):
        assert _make(name, {**CASES[name].on, option: value})(image()).shape == (3, *SIZE)


def test_table_of_sampling_arguments():
    assert {name for name, _ in SAMPLING} == {
        "RandomCropPadResize", "RandomRotation", "RandomTranslate", "RandomShear", "RandomAffine",
        "RandomZoom", "RandomPerspective", "ElasticTransform",
    }
    assert len(SAMPLING) == 15  # RandomCropPadResize has no padding argument


# ===========================
# Geometry
# ===========================
def _ends(draws, transform, img):
    """Apply the transform with every parameter at the lower, then at the upper end."""
    results = []
    for fraction in (0, 1):
        draws(fraction)
        results.append(host(transform(img)))
    return results


def _rotation(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return [[c, -s], [s, c]]


def _shifted(img, dx, dy):
    """Move the content by whole pixels, right and down for positive values, over zeros."""
    height, width = img.shape[1:]
    padded = np.pad(img, ((0, 0), (abs(dy),) * 2, (abs(dx),) * 2))
    top, left = abs(dy) - dy, abs(dx) - dx
    return padded[:, top:top + height, left:left + width]


def test_flips(device):
    img = image()
    for cls, expected in (
        (RandomHorizontalFlip, img[:, :, ::-1]),
        (RandomVerticalFlip, img[:, ::-1]),
    ):
        flip = cls(p=1)
        once = flip(backend.xp.asarray(img, dtype=backend.DTYPE))
        assert_image(once, expected, device=device)
        assert_image(flip(once), img, device=device)


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("make", [
    lambda mode: RandomRotation(90, mode=mode),
    lambda mode: RandomAffine(90, translate=0, scale=(1, 1), shear_deg=0, mode=mode),
], ids=["RandomRotation", "RandomAffine"])
def test_rotation_by_90_degrees(lunar, draws, make, mode):
    img = image(3, 7, 7)
    expected = [np.rot90(img, k, axes=(1, 2)) for k in (1, -1)]
    assert_both_ends(_ends(draws, make(mode), img), expected)


@pytest.mark.parametrize("padding", ["border", "zeros"])
@pytest.mark.parametrize("make", [
    lambda **options: RandomRotation(30, **options),
    lambda **options: RandomAffine(30, translate=0, scale=(1, 1), shear_deg=0, **options),
], ids=["RandomRotation", "RandomAffine"])
def test_rotation_of_a_rectangle(lunar, draws, make, padding):
    img = image(3, 7, 10)
    expected = [
        torch_warp(img, around_center(_rotation(a), 7, 10), padding=padding) for a in (30, -30)
    ]
    assert_both_ends(_ends(draws, make(padding=padding), img), expected)


def test_translation_by_whole_pixels(lunar, draws):
    img = image()
    expected = [_shifted(img, 3, 3), _shifted(img, -3, -3)]
    assert_both_ends(_ends(draws, RandomTranslate(3), img), expected)
    # In RandomAffine the range is a fraction of the width 16 and of the height 12.
    affine = RandomAffine(0, translate=0.25, scale=(1, 1), shear_deg=0)
    expected = [_shifted(img, 4, 3), _shifted(img, -4, -3)]
    assert_both_ends(_ends(draws, affine, img), expected)


def test_translation_range(lunar):
    """On an image of coordinates the change of the values is the shift itself."""
    img, transform = coordinates(9, 11), RandomTranslate(3, padding="border")
    shifts = np.array([(transform(img) - img)[:, 4, 5] for _ in range(400)])
    assert np.abs(shifts).max() <= 3
    # A uniform value from [-3, 3] has the mean 0 and the deviation 3 / sqrt(3).
    np.testing.assert_allclose(shifts.mean(axis=0), 0, atol=5 * np.sqrt(3 / 400))
    np.testing.assert_allclose(shifts.std(axis=0), np.sqrt(3), rtol=0.15)
    assert abs(np.corrcoef(shifts.T)[0, 1]) < 5 / np.sqrt(400)


SCALING = {
    "RandomZoom": lambda scale, **options: RandomZoom(scale, **options),
    "RandomAffine": lambda scale, **options: RandomAffine(0, 0, scale, 0, **options),
}


@pytest.mark.parametrize("padding", ["border", "zeros"])
@pytest.mark.parametrize("scale", [2, 0.5])
@pytest.mark.parametrize("name", SCALING)
def test_scale(lunar, name, scale, padding):
    """scale = 2 makes objects twice as large, so the output reads half the distance."""
    img = image(3, 7, 10)
    matrix = around_center(np.eye(2) / scale, 7, 10)
    actual = SCALING[name]((scale, scale), padding=padding)(img)
    assert_image(actual, torch_warp(img, matrix, padding=padding))


def test_shear(lunar, draws):
    """tan(angle) is the shift per pixel of distance from the center."""
    img, tan = image(3, 7, 10), 0.5
    angle = np.rad2deg(np.arctan(tan))
    expected = [
        torch_warp(img, around_center([[1, t], [t, 1]], 7, 10), padding="border")
        for t in (tan, -tan)
    ]
    assert_both_ends(_ends(draws, RandomShear(angle, padding="border"), img), expected)
    expected = [
        torch_warp(img, around_center([[1, t], [0, 1]], 7, 10), padding="border")
        for t in (tan, -tan)
    ]
    affine = RandomAffine(0, translate=0, scale=(1, 1), shear_deg=angle, padding="border")
    assert_both_ends(_ends(draws, affine, img), expected)


@pytest.mark.parametrize("fraction", [0, 0.2, 1])
def test_affine_with_all_parameters(lunar, draws, fraction):
    """The output offset d reads the offset R S d / scale + shift: S and the scale come first."""
    img, sign = image(3, 7, 10), 2 * fraction - 1
    draws(fraction)
    transform = RandomAffine(30, translate=0.1, scale=(0.6, 1.4), shear_deg=25, padding="border")
    shear = [[1, np.tan(np.deg2rad(25 * sign))], [0, 1]]
    shift = sign * 0.1 * np.array([10, 7])
    # The docstring does not say which way a positive angle turns.
    expected = [
        around_center(_rotation(a) @ np.array(shear) / (1 + 0.4 * sign), 7, 10, shift)
        for a in (30 * sign, -30 * sign)
    ]
    out = transform(img)
    assert any(matches(out, torch_warp(img, m, padding="border")) for m in expected)


def test_parameters_of_one_transform_are_independent(lunar):
    """On an image of coordinates the matrix and the shift can be read from the result."""
    img, n = coordinates(9, 11), 400

    def matrices(transform):
        """Return the arrays (2, 2, n) with the matrix and (2, n) with the shift."""
        out = np.stack([transform(img) for _ in range(n)], axis=-1)
        center = out[:, 4, 5]
        matrix = np.stack([out[:, 4, 6] - center, out[:, 5, 5] - center], axis=1)
        return matrix, center - np.array([[5], [4]])

    # Small ranges, so that the 3x3 pixels in the middle never read outside the image.
    matrix, _ = matrices(RandomShear(20, padding="border"))
    results = [np.stack([matrix[0, 1], matrix[1, 0]])]
    matrix, shift = matrices(RandomAffine(20, 0.1, (0.7, 1.3), 15, padding="border"))
    # The matrix is R(angle) [[1, tan(shear)], [0, 1]] / scale, so its first column is
    # (cos, sin) / scale up to the sign, and its columns have the product tan(shear) / scale^2.
    scale = 1 / np.hypot(matrix[0, 0], matrix[1, 0])
    angle = np.arctan2(matrix[1, 0], matrix[0, 0])
    shear = np.sum(matrix[:, 0] * matrix[:, 1], axis=0) * scale**2
    results.append(np.stack([angle, scale, shear, *shift]))
    for parameters in results:
        correlation = np.corrcoef(parameters) - np.eye(len(parameters))
        assert np.abs(correlation).max() < 5 / np.sqrt(n)


def test_affine_without_translation_keeps_the_center(lunar):
    img, transform = image(3, 7, 9), RandomAffine(40, translate=0, scale=(0.6, 1.5), shear_deg=20)
    for _ in range(10):
        assert_image(transform(img)[:, 3, 4], img[:, 3, 4])


def test_perspective_with_equal_shifts_of_the_corners(lunar, draws):
    """Corners moved by the same vector give a translation."""
    img = image()
    expected = [_shifted(img, 4, 3), _shifted(img, -4, -3)]
    assert_both_ends(_ends(draws, RandomPerspective(0.25, p=1), img), expected)


def test_perspective_moves_the_corners_within_the_range(device):
    img = backend.xp.asarray(coordinates(*SIZE), dtype=backend.DTYPE)
    transform = RandomPerspective(0.1, p=1, padding="border")
    limit = np.array([1.6, 1.2])[:, None, None]  # 0.1 of the width and of the height
    corners = np.ix_(range(2), [0, -1], [0, -1])
    moves = np.array([(host(transform(img)) - host(img))[corners] for _ in range(20)])
    assert np.all(np.abs(moves) <= limit + 1e-4)
    assert moves.std() > 0.2


# ===========================
# Crops
# ===========================
@pytest.mark.parametrize("pad", [0, 1])
def test_random_crop_takes_every_window(lunar, pad):
    img = image(2, 5, 6)
    padded = np.pad(img, ((0, 0), (pad, pad), (pad, pad)))
    out_h, out_w = 4, 5
    windows = [
        padded[:, y:y + out_h, x:x + out_w]
        for y in range(5 + 2 * pad - out_h + 1) for x in range(6 + 2 * pad - out_w + 1)
    ]
    transform = RandomCropPadResize((out_h, out_w), pad=pad)
    seen = set()
    for _ in range(25 * len(windows)):
        out = transform(img)
        found = [i for i, window in enumerate(windows) if np.array_equal(out, window)]
        assert len(found) == 1
        seen.update(found)
    assert seen == set(range(len(windows)))


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("pad", [0, 2])
@pytest.mark.parametrize(("size", "out_size"), [
    ((24, 32), (40, 40)), ((5, 20), (16, 8)), ((20, 5), (8, 16)), ((3, 3), (10, 21)),
], ids=str)
def test_crop_enlarges_a_small_image(lunar, size, out_size, pad, mode):
    transform = RandomCropPadResize(out_size, pad=pad, mode=mode)
    for seed in range(5):
        backend.set_seed(seed)
        out = transform(image(3, *size))
        assert out.shape == (3, *out_size)
        # The crop fits in the enlarged image, so without padding it has no empty pixels.
        ones = transform(np.ones((1, *size)))
        assert ones.max() == pytest.approx(1)
        assert pad or ones.min() == pytest.approx(1)


def test_crop_enlarges_with_the_proportions_kept(lunar):
    """5x20 needs the factor 16 / 5 to hold 16 rows, so it becomes 16x64 and not 16x20."""
    out = RandomCropPadResize((16, 8), pad=0)(coordinates(5, 20))
    # The corners stay in place: 63 steps cover 19 pixels in x, and 15 steps 4 pixels in y.
    np.testing.assert_allclose(np.diff(out[0], axis=1), 19 / 63, atol=1e-12)
    np.testing.assert_allclose(np.diff(out[1], axis=0), 4 / 15, atol=1e-12)


def test_crop_with_p_0_resizes_the_whole_image(device):
    import torch

    img = image()
    for out_size in ((20, 9), 8):
        expected = torch.nn.functional.interpolate(
            torch.tensor(img)[None], size=out_size, mode="bilinear", align_corners=True
        )[0].numpy()
        transform = RandomCropPadResize(out_size, p=0)
        out = transform(backend.xp.asarray(img, dtype=backend.DTYPE))
        assert_image(out, expected, device=device)


def test_five_and_ten_crops(device):
    img = image(3, 8, 11)
    x = backend.xp.asarray(img, dtype=backend.DTYPE)
    expected = [
        img[:, :4, :5], img[:, :4, -5:], img[:, -4:, :5], img[:, -4:, -5:], img[:, 2:6, 3:8],
    ]
    flipped = [crop[:, :, ::-1] for crop in expected]
    for crops, reference in (
        (FiveCrop((4, 5))(x), expected),
        (TenCrop((4, 5))(x), expected + flipped),
        ([CenterCrop((4, 5))(x)], expected[-1:]),
    ):
        for a, b in zip(crops, reference, strict=True):
            assert_image(a, b, device=device)
    for crop in FiveCrop((8, 11))(x):
        assert_image(crop, img, device=device)


def test_crop_with_one_number_is_a_square(lunar):
    img = image(3, 8, 10)
    assert_image(CenterCrop(4)(img), img[:, 2:6, 3:7])
    assert [crop.shape for crop in FiveCrop(4)(img)] == [(3, 4, 4)] * 5
    assert RandomCropPadResize(4)(img).shape == (3, 4, 4)


@pytest.mark.parametrize("size", [(9, 4), (4, 12), (9, 12)], ids=str)
@pytest.mark.parametrize("cls", [CenterCrop, FiveCrop, TenCrop])
def test_crop_larger_than_the_image(lunar, cls, size):
    with pytest.raises(ValueError, match="(?i)crop|size|small|large"):
        cls(size)(image(3, 8, 11))


# ===========================
# Blur
# ===========================
def _blurs(transform, img):
    """Return the results of ten seeds, enough to see both directions of MotionBlur."""
    results = []
    for seed in range(10):
        backend.set_seed(seed)
        results.append(host(transform(img)))
    return results


# The kernels have up to 13 weights. In the last sizes they are larger than the image.
BLUR_SIZES = [(13, 17), (3, 4), (1, 9), (2, 1), (1, 1)]


@pytest.mark.parametrize("size", BLUR_SIZES, ids=str)
@pytest.mark.parametrize("sigma", [0.3, 0.8, 2.0])
def test_gaussian_blur(device, sigma, size):
    img = image(3, *size)
    out = GaussianBlur((sigma, sigma), p=1)(backend.xp.asarray(img, dtype=backend.DTYPE))
    assert_image(out, torch_blur(img, gaussian_kernel(sigma)), device=device)


@pytest.mark.parametrize("size", BLUR_SIZES, ids=str)
@pytest.mark.parametrize("ksize", [3, 7])
def test_motion_blur(device, ksize, size):
    """The mean of ksize pixels in a row or in a column, chosen at random."""
    img = image(3, *size)
    expected = [torch_blur(img, np.full(ksize, 1 / ksize), axes=(axis,)) for axis in (1, 2)]
    transform = MotionBlur(ksize, p=1)
    seen = set()
    for out in _blurs(transform, backend.xp.asarray(img, dtype=backend.DTYPE)):
        found = [axis for axis, b in enumerate(expected) if matches(out, b, atol=1e-5)]
        assert found
        seen.update(found)
    assert seen == {0, 1}


def test_blur_inside_the_image(device):
    """Pixels farther from the edge than the radius do not depend on the padding."""
    img = image(3, 13, 17)
    x = backend.xp.asarray(img, dtype=backend.DTYPE)
    inside = np.s_[:, 3:-3, 3:-3]
    expected = torch_blur(img, gaussian_kernel(1.1))
    assert_image(GaussianBlur((1.1, 1.1), p=1)(x)[inside], expected[inside], device=device)
    expected = [torch_blur(img, np.full(7, 1 / 7), axes=(axis,))[inside] for axis in (1, 2)]
    counts = [
        sum(matches(out[inside], b, atol=1e-5) for out in _blurs(MotionBlur(7, p=1), x))
        for b in expected
    ]
    assert min(counts) > 0 and sum(counts) == 10


@pytest.mark.parametrize("make", [
    lambda: GaussianBlur((2, 2), p=1), lambda: MotionBlur(9, p=1),
], ids=["GaussianBlur", "MotionBlur"])
@pytest.mark.parametrize("size", BLUR_SIZES, ids=str)
def test_blur_keeps_a_constant_image(lunar, make, size):
    img = np.full((3, *size), 0.7)
    for out in _blurs(make(), img):
        assert_image(out, img)


@pytest.mark.parametrize("ksize", [4, 2, 0, -3])
def test_motion_blur_needs_an_odd_size(lunar, ksize):
    with pytest.raises(ValueError, match="ksize"):
        MotionBlur(ksize)


def test_motion_blur_of_one_pixel_changes_nothing(lunar):
    img = image()
    assert_image(MotionBlur(1, p=1)(img), img)


# ===========================
# Color
# ===========================
GRAY = np.array([0.2989, 0.5870, 0.1140])  # luma weights of ITU-R BT.601


def _clip(x):
    return np.clip(x, 0, 1)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("fraction", [0, 1])
def test_color_jitter(lunar, draws, fraction, channels):
    img = image(channels)
    draws(fraction)
    sign = 2 * fraction - 1
    assert_image(ColorJitter(brightness=0.3)(img), _clip(img + sign * 0.3))
    mean = img.mean(axis=(1, 2), keepdims=True)
    contrast = mean + (1 + sign * 0.6) * (img - mean)
    assert_image(ColorJitter(contrast=0.6)(img), _clip(contrast))
    # Both: the brightness first, and the values are clipped only once at the end.
    expected = _clip(contrast + sign * 0.3)
    assert_image(ColorJitter(brightness=0.3, contrast=0.6)(img), expected)
    if channels == 1:
        assert_image(ColorJitter(saturation=0.6, hue=0.5)(img), img)
        return
    gray = np.tensordot(GRAY, img, axes=1)
    expected = _clip(gray + (1 + sign * 0.6) * (img - gray))
    assert_image(ColorJitter(saturation=0.6)(img), expected)


@pytest.mark.parametrize("strength", [
    1.0, *(pytest.param(s, marks=pytest.mark.xfail(strict=True, reason="K-833")) for s in (1.5, 4.0)),
])
def test_strong_color_jitter_never_inverts(lunar, draws, strength):
    """The factor ends at 0, which is the mean of the channel or the gray image."""
    img = image()
    mean = np.broadcast_to(img.mean(axis=(1, 2), keepdims=True), img.shape)
    gray = np.broadcast_to(np.tensordot(GRAY, img, axes=1), img.shape)
    draws(0)
    assert_image(ColorJitter(contrast=strength)(img), mean)
    assert_image(ColorJitter(saturation=strength)(img), gray)
    draws(1)
    assert_image(ColorJitter(contrast=strength)(img), _clip(mean + (1 + strength) * (img - mean)))
    assert_image(ColorJitter(saturation=strength)(img), _clip(gray + (1 + strength) * (img - gray)))


def test_hue_rotates_the_color_plane(lunar, draws):
    """hue = 0.25 turns the (U, V) plane of YUV by 45 degrees and keeps the brightness Y."""
    img = 0.35 + 0.3 * image()  # far enough from 0 and 1 to avoid clipping
    # The definition of YUV: Y is the luma, U = 0.436 (B - Y) / (1 - 0.114) and
    # V = 0.615 (R - Y) / (1 - 0.299).
    luma = np.array([0.299, 0.587, 0.114])
    blue = 0.436 / (1 - 0.114) * (np.array([0, 0, 1]) - luma)
    red = 0.615 / (1 - 0.299) * (np.array([1, 0, 0]) - luma)
    to_yuv = np.stack([luma, blue, red])
    expected = []
    for degrees in (45, -45):
        turn = np.eye(3)
        turn[1:, 1:] = _rotation(degrees)
        matrix = np.linalg.inv(to_yuv) @ turn @ to_yuv
        expected.append(np.tensordot(matrix, img, axes=1))
    assert all(e.min() > 0 and e.max() < 1 for e in expected)
    # The published coefficients have five digits.
    actual = _ends(draws, ColorJitter(hue=0.25), img)
    assert any(
        matches(actual[0], a, 1e-4) and matches(actual[1], b, 1e-4)
        for a, b in (expected, expected[::-1])
    )


@pytest.mark.parametrize("gamma", [0.5, 1, 2.2])
def test_gamma(lunar, gamma):
    img = image()
    assert_image(GammaCorrection((gamma, gamma), p=1)(img), img**gamma)


def test_grayscale(lunar):
    img = image()
    expected = np.broadcast_to(np.tensordot(GRAY, img, axes=1), img.shape)
    assert_image(RandomGrayscale(p=1)(img), expected)
    one = image(1)
    assert_image(RandomGrayscale(p=1)(one), one)


def test_invert_and_solarize(lunar):
    img = image()
    assert_image(Invert(p=1)(img), 1 - img)
    img[0, 0, :3] = 0.3, 0.29, 0.31  # the threshold itself is inverted
    assert_image(Solarize(0.3, p=1)(img), np.where(img >= 0.3, 1 - img, img))


@pytest.mark.parametrize("bits", [1, 3, 8])
def test_posterize(lunar, bits):
    img, top = image(), 2**bits - 1
    out = Posterize(bits, p=1)(img)
    assert_image(out, np.round(img * top) / top)
    assert len(np.unique(out)) <= 2**bits


@pytest.mark.parametrize("bins", [2, 10, 256])
def test_histogram_equalize(lunar, bins):
    """Each pixel becomes the share of pixels of its channel in its bin or in a lower one."""
    img = image() ** 2
    bin_of = np.minimum(np.floor(img * bins), bins - 1)
    expected = [[[np.mean(c <= value) for value in row] for row in c] for c in bin_of]
    assert_image(HistogramEqualize(bins, p=1)(img), np.array(expected), atol=1e-6)


def test_histogram_equalize_of_a_constant_image(lunar):
    """All pixels are in one bin, so its share is 1. A gray image must not become black."""
    assert_image(HistogramEqualize(p=1)(np.full((1, 4, 4), 0.5)), np.ones((1, 4, 4)), atol=1e-6)


def test_jpeg_artifacts_round_the_values(lunar):
    """Rounding to the step 1 / q moves a value by at most 1 / (2q)."""
    img = image()
    change = np.abs(FakeJPEGArtifacts(q=(5, 5), p=1)(img) - img)
    assert 0.08 < change.max() <= 0.1 + 1e-12


def test_jpeg_artifacts_depend_on_the_block(lunar):
    img = image()
    results = [FakeJPEGArtifacts(block, q=(5, 5), p=1)(img) for block in (4, 8)]
    assert not np.array_equal(*results)


@pytest.mark.parametrize(("size", "block"), [((12, 16), 4), ((10, 13), 4), ((3, 20), 8)], ids=str)
def test_jpeg_artifacts_of_each_block(device, size, block):
    """
    In each block of each channel the differences from the mean are rounded to the step 1 / q.

    Blocks cut by the right and bottom edge use the mean of their real pixels only.
    """
    img, q, expected = image(3, *size), 5, np.empty((3, *size))
    for c in range(3):
        for y in range(0, size[0], block):
            for x in range(0, size[1], block):
                part = img[c, y:y + block, x:x + block]
                rounded = part.mean() + np.round((part - part.mean()) * q) / q
                expected[c, y:y + block, x:x + block] = rounded
    actual = FakeJPEGArtifacts(block, q=(q, q), p=1)(backend.xp.asarray(img, dtype=backend.DTYPE))
    assert_image(actual, _clip(expected), device=device)


def test_jpeg_quality_takes_both_ends(lunar):
    img = image()
    expected = {q: FakeJPEGArtifacts(q=(q, q), p=1)(img) for q in (2, 3, 4)}
    transform, seen = FakeJPEGArtifacts(q=(2, 4), p=1), set()
    for _ in range(60):
        out = transform(img)
        found = [q for q, b in expected.items() if np.array_equal(out, b)]
        assert len(found) == 1
        seen.update(found)
    assert seen == {2, 3, 4}


# ===========================
# Noise and removed pixels
# ===========================
def test_gaussian_noise(lunar):
    std, img = 0.05, np.full((3, 64, 64), 0.5)
    noise = GaussianNoise(std, p=1)(img) - img
    # Five standard errors: std / sqrt(n) for the mean and std / sqrt(2n) for the deviation.
    assert abs(noise.mean()) <= 5 * std / np.sqrt(noise.size)
    assert abs(noise.std() - std) <= 5 * std / np.sqrt(2 * noise.size)
    # The channels have separate noise.
    assert abs(np.corrcoef(noise[0].ravel(), noise[1].ravel())[0, 1]) <= 5 / 64


def test_salt_and_pepper(lunar):
    img, amount, salt = 0.25 + image(3, 100, 100) / 2, 0.2, 0.3
    out = SaltPepperNoise(amount, salt_vs_pepper=salt, p=1)(img)
    changed = (out != img).any(axis=0)
    # A chosen pixel is white or black in all channels, and the others stay.
    assert np.array_equal(out[:, ~changed], img[:, ~changed])
    values = out[:, changed]
    assert np.all(values == values[0]) and set(np.unique(values)) == {0, 1}
    # Five standard deviations of a share p in n pixels.
    assert abs(changed.mean() - amount) <= 5 * np.sqrt(amount * (1 - amount) / 1e4)
    assert abs(values.mean() - salt) <= 5 * np.sqrt(salt * (1 - salt) / changed.sum())


def _changed_box(out, img):
    """Return the box of the changed pixels after checking that it is a full rectangle."""
    changed = (out != img).any(axis=0)
    rows, columns = np.flatnonzero(changed.any(axis=1)), np.flatnonzero(changed.any(axis=0))
    box = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    assert changed[box].all() and changed.sum() == changed[box].size
    return box


@pytest.mark.parametrize("cls", [RandomErasing, Cutout])
def test_erasing(device, cls):
    img = image(3, 20, 30)
    x = backend.xp.asarray(img, dtype=backend.DTYPE)
    corners, values = set(), []
    for _ in range(30):
        out = host(cls(p=1, area=(0.2, 0.2), aspect=(1.5, 1.5))(x))
        box = _changed_box(out, host(x))
        height, width = out[0][box].shape
        # height / width = 1.5 and height * width = 0.2 * 600, up to rounding of the sides.
        assert abs(height - np.sqrt(120 * 1.5)) <= 0.5 and abs(width - np.sqrt(120 / 1.5)) <= 0.5
        corners.add((box[0].start, box[1].start))
        values.append(out[:, box[0], box[1]].ravel())
    assert len(corners) > 10
    values = np.concatenate(values)
    # Uniform values from [0, 1) have the mean 1/2 and the deviation 1 / sqrt(12).
    assert abs(values.mean() - 0.5) <= 5 / np.sqrt(12 * values.size)
    assert abs(values.std() - 1 / np.sqrt(12)) <= 0.01


def test_erasing_with_a_value_and_ranges(lunar):
    img, areas = 0.1 + image(3, 40, 40) / 2, []
    transform = RandomErasing(p=1, area=(0.1, 0.3), aspect=(0.5, 2), value=0.75)
    for _ in range(60):
        out = transform(img)
        box = _changed_box(out, img)
        assert np.all(out[:, box[0], box[1]] == 0.75)
        height, width = out[0][box].shape
        areas.append(height * width / 1600)
        assert 0.4 < height / width < 2.3
    assert 0.09 < min(areas) < 0.14 and 0.26 < max(areas) < 0.32


def _erased_sides(transform, size, n):
    """Return the heights and the widths of n erased rectangles."""
    img, sides = np.zeros((1, *size)), []
    for _ in range(n):
        out = transform(img)
        sides.append(out[0][_changed_box(out, img)].shape)
    return np.array(sides).T


@pytest.mark.xfail(strict=True, reason="K-832")
@pytest.mark.parametrize("cls", [RandomErasing, Cutout])
def test_erasing_has_no_preferred_direction(lunar, cls):
    """With the ends 1/a and a, tall and wide rectangles are equally likely."""
    n = 1500
    heights, widths = _erased_sides(cls(p=1, value=1), (100, 100), n)
    tall = np.mean(heights > widths) + np.mean(heights == widths) / 2
    # The default range (0.3, 3.3) has the logarithm 0 almost in the middle: 49.8% are tall.
    assert abs(tall - 0.5) <= 5 * 0.5 / np.sqrt(n)
    # The logarithm of the proportions is uniform, with the deviation (log 3.3 - log 0.3) / sqrt(12).
    expected = np.log(3.3 / 0.3) / np.sqrt(12)
    np.testing.assert_allclose(np.std(np.log(heights / widths)), expected, rtol=0.05)


@pytest.mark.parametrize(("size", "area"), [
    ((100, 100), (0.02, 0.2)), ((32, 32), (0.02, 0.2)),
    pytest.param((24, 120), (0.1, 0.1), marks=pytest.mark.xfail(strict=True, reason="K-832")),
    pytest.param((120, 24), (0.1, 0.1), marks=pytest.mark.xfail(strict=True, reason="K-832")),
], ids=str)
def test_erasing_keeps_the_area_and_the_proportions(lunar, size, area):
    """
    A rectangle that does not fit is drawn again, so its sides follow the arguments.

    On the image 24x120 every fifth draw is too tall: 288 pixels fit only below the ratio 2.
    """
    pixels = size[0] * size[1]
    heights, widths = _erased_sides(RandomErasing(p=1, area=area, value=1), size, 400)
    # Rounding moves each side by up to half a pixel.
    low, high = (heights - 0.5) * (widths - 0.5), (heights + 0.5) * (widths + 0.5)
    assert np.all(high >= area[0] * pixels) and np.all(low <= area[1] * pixels)
    assert np.all((heights + 0.5) / (widths - 0.5) >= 0.3)
    assert np.all((heights - 0.5) / (widths + 0.5) <= 3.3)


def test_erasing_where_nothing_fits(lunar):
    """After ten draws the last rectangle is cut, because p is the probability of a change."""
    heights, widths = _erased_sides(RandomErasing(p=1, value=1), (1, 100), 200)
    assert np.all(heights == 1) and np.all(widths >= 1) and np.all(widths <= 9)
    heights, widths = _erased_sides(RandomErasing(p=1, area=(0.5, 0.5), aspect=(9, 9), value=1),
                                    (20, 20), 10)
    assert np.all(heights == 20) and np.all(widths == 5)  # sqrt(200 / 9) = 4.7


@pytest.mark.xfail(strict=True, reason="K-832")
@pytest.mark.parametrize("cls", [RandomErasing, Cutout])
def test_erasing_with_a_wrong_aspect(lunar, cls):
    for aspect in ((0, 1), (-0.5, 2), (1, 0)):
        with pytest.raises(ValueError, match="^aspect must"):
            cls(aspect=aspect)


def _grid_lines(out, img):
    """Return the zeroed rows and columns. All other pixels must be unchanged."""
    zero = (out == 0).all(axis=0)
    rows, columns = zero.all(axis=1), zero.all(axis=0)
    lines = rows[:, None] | columns[None]
    assert np.array_equal(zero, lines)
    assert np.array_equal(out[:, ~lines], img[:, ~lines])
    return rows, columns


def test_grid_mask_removes_rows_and_columns(lunar):
    img = 0.1 + image(3, 24, 36) / 2
    for _ in range(20):
        rows, columns = _grid_lines(GridMask(p=1, d=(6, 6), ratio=0.5)(img), img)
        assert rows.any() and columns.any()
        # Stripes repeat every 6 pixels after the first one.
        for line in (rows, columns):
            start = np.flatnonzero(line)[0]
            expected = (np.arange(line.size) - start) % 6 < 3
            assert np.array_equal(line[start + 3:], expected[start + 3:]) or start == 0


@pytest.mark.parametrize("ratio", [0.25, 0.5])
def test_grid_mask_share(lunar, ratio):
    """A side with whole periods has the share ratio of its lines removed for every offset."""
    img = 0.1 + image(3, 24, 36) / 2
    for _ in range(20):
        for line in _grid_lines(GridMask(p=1, d=(12, 12), ratio=ratio)(img), img):
            assert line.mean() == ratio


def test_grid_mask_offsets_and_period(lunar):
    """Every period from d, both ends included, and separate offsets for rows and columns."""
    img, transform = np.ones((1, 40, 40)), GridMask(p=1, d=(4, 6), ratio=0.25)
    periods, offsets = set(), set()
    for _ in range(300):
        # A stripe is int(0.25 d) = 1 pixel wide, so the zeroed lines are d pixels apart.
        rows, columns = (np.flatnonzero(line) for line in _grid_lines(transform(img), img))
        assert set(np.diff(rows)) == set(np.diff(columns)) and len(set(np.diff(rows))) == 1
        periods.add(int(rows[1] - rows[0]))
        if rows[1] - rows[0] == 4:
            offsets.add((int(rows[0]), int(columns[0])))
    assert periods == {4, 5, 6}
    # About 100 draws of 16 pairs: a pair is missed with the probability (15 / 16)^100 = 0.2%.
    assert len(offsets) >= 12


@pytest.mark.xfail(strict=True, reason="K-831")
@pytest.mark.parametrize("size", [(8, 128), (128, 8), (16, 16), (2, 2), (3, 40)], ids=str)
def test_grid_mask_never_removes_the_whole_image(lunar, size):
    """The period is at most the shorter side, so every side has a row or column that stays."""
    img, transform = np.ones((1, *size)), GridMask(p=1)
    shares = [transform(img).mean() for _ in range(500)]
    assert min(shares) > 0 and max(shares) < 1


@pytest.mark.xfail(strict=True, reason="K-831")
def test_grid_mask_on_an_image_with_one_row(lunar):
    """The stripe of the period 1 has the width int(ratio) = 0, so nothing is removed."""
    for size in ((1, 100), (100, 1), (1, 1)):
        img = image(3, *size)
        assert_image(GridMask(p=1)(img), img)


@pytest.mark.xfail(strict=True, reason="K-831")
def test_grid_mask_limits_the_period_only_for_small_images(lunar):
    """A side equal to the period is not limited: the stripes are 16 of 32 pixels wide."""
    img = np.ones((1, 32, 50))
    for _ in range(20):
        rows, columns = _grid_lines(GridMask(p=1, d=(32, 32))(img), img)
        assert rows.sum() == 16
        assert len(np.flatnonzero(np.diff(columns.astype(int)))) in (2, 3, 4)
    img = np.ones((1, 50, 10))
    rows, columns = _grid_lines(GridMask(p=1, d=(32, 32))(img), img)
    assert columns.sum() == 5 and rows.sum() == 25


def test_channel_dropout(device):
    img = image()
    x = backend.xp.asarray(img, dtype=backend.DTYPE)
    dropped = []
    for _ in range(30):
        out = host(RandomChannelDropout(p=1, drop_value=0.5)(x))
        changed = [c for c in range(3) if not np.array_equal(out[c], host(x)[c])]
        assert len(changed) == 1 and np.all(out[changed] == 0.5)
        dropped += changed
    assert set(dropped) == {0, 1, 2}
    # The only channel is never removed.
    assert_image(RandomChannelDropout(p=1)(x[:1]), img[:1], device=device)


# ===========================
# Elastic distortion
# ===========================
def test_elastic_displacement(lunar):
    """
    Far from the edges the shifts are alpha times blurred unit noise.

    The blur sums k_i k_j n_ij, so the deviation of a shift is alpha * sum(k^2).
    """
    alpha, sigma, size = 3.0, 1.0, 48
    img, transform = coordinates(size, size), ElasticTransform(alpha, sigma, p=1)
    inside = np.s_[:, 12:-12, 12:-12]
    shifts = np.stack([(transform(img) - img)[inside] for _ in range(12)], axis=1)
    std = alpha * np.sum(gaussian_kernel(sigma) ** 2)
    # Neighbours are correlated over about 4 pi sigma^2 = 13 pixels, which leaves about
    # 24 * 24 * 12 / 13 = 530 separate values. Five standard errors are then 15%.
    np.testing.assert_allclose(shifts.std(axis=(1, 2, 3)), std, rtol=0.15)
    np.testing.assert_allclose(shifts.mean(axis=(1, 2, 3)), 0, atol=5 * std / np.sqrt(530))
    assert abs(np.corrcoef(shifts[0].ravel(), shifts[1].ravel())[0, 1]) < 5 / np.sqrt(530)


def test_elastic_special_cases(lunar):
    img = image()
    assert_image(ElasticTransform(alpha=0, p=1)(img), img)
    # Nearest sampling only moves pixels, and border padding keeps a constant image.
    out = ElasticTransform(alpha=20, sigma=1, p=1, mode="nearest")(img)
    assert np.isin(out, img).all() and not np.array_equal(out, img)
    ones = np.ones((1, *SIZE))
    assert_image(ElasticTransform(alpha=20, sigma=1, p=1)(ones), ones)


# ===========================
# Normalize
# ===========================
MEAN, STD = [0.4, 0.5, 0.3], [0.2, 0.25, 0.3]


def _normalized(img, mean=MEAN, std=STD, eps=1e-6):
    mean, std = np.reshape(mean, (-1, 1, 1)), np.reshape(std, (-1, 1, 1))
    return (scaled(img) - mean) / (std + eps)


def test_normalize(device):
    img = image()
    x = backend.xp.asarray(img, dtype=backend.DTYPE)
    assert_image(Normalize(MEAN, STD)(x), _normalized(img), device=device)
    assert_image(Normalize(0.5, 0.2)(x), _normalized(img, 0.5, 0.2), device=device)
    assert_image(Normalize(MEAN, 0, eps=0.5)(x), _normalized(img, MEAN, 0, 0.5), device=device)


@pytest.mark.gpu
def test_normalize_after_a_change_of_the_device(lunar, gpu):
    backend.set_dtype("float32")
    img = image(dtype=np.float32)
    on_cpu = Normalize(MEAN, STD)
    backend.use_gpu(warmup=False)
    on_gpu = Normalize(MEAN, STD)
    assert_image(on_cpu(gpu.asarray(img)), _normalized(img), device="gpu")
    backend.use_cpu()
    assert_image(on_gpu(img), _normalized(img), device="cpu")


def test_normalize_after_a_change_of_the_dtype(lunar):
    transform, img = Normalize(MEAN, STD), image(dtype=np.float32)
    backend.set_dtype("float32")
    assert_image(transform(img), _normalized(img), device="cpu")


def test_normalize_with_statistics_of_other_channels(lunar):
    """Three means must not turn a gray image into three channels."""
    with pytest.raises(ValueError, match="(?i)channel"):
        Normalize(MEAN, STD)(image(1))


# ===========================
# Mixup and cutmix
# ===========================
MIXES = {"mixup": mixup_batch, "cutmix": cutmix_batch}
N, K = 6, 4
CLASSES = int64([0, 3, 1, 3, 2, 0])
SOFT = np.random.default_rng(5).dirichlet(np.ones(K), N)


def _marked(size=(8, 10)):
    """Return a batch where channel i of sample i is 1, so a mix shows its sources."""
    return np.eye(N)[:, :, None, None] * np.ones((1, 1, *size))


def _weights(out):
    """
    Read from a mix of _marked images how much of each sample is in each result.

    Returns the matrix W with W[i, j] = the share of sample j in result i.
    """
    return host(out).astype(np.float64).mean(axis=(2, 3))


def _check_weights(weights):
    """Return lambda after checking W = lambda * I + (1 - lambda) * P for a permutation P."""
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-5)
    own = np.diag(weights)
    lam = own.min()  # a sample mixed with itself has 1 on the diagonal
    assert np.all(np.isclose(own, lam, atol=1e-5) | np.isclose(own, 1, atol=1e-5))
    others = weights - np.diag(own)
    assert np.all((np.abs(others) < 1e-5).sum(axis=1) >= N - 1)
    return lam


@pytest.mark.parametrize("labels", ["one_hot", "soft"])
@pytest.mark.parametrize("name", MIXES)
def test_mix_of_images_and_labels(device, name, labels):
    x, y = _marked(), np.eye(K)[CLASSES] if labels == "one_hot" else SOFT
    lams = []
    for seed in range(12):
        backend.set_seed(seed)
        active = [backend.xp.asarray(a, dtype=backend.DTYPE) for a in (x, y)]
        x2, y2 = MIXES[name](*active, alpha=1.0)
        weights = _weights(x2)
        lams.append(_check_weights(weights))
        # The label weights are the same shares: in cutmix those of the pasted pixels.
        assert_image(y2, weights @ y, device=device, atol=1e-5)
        assert x2.shape == x.shape and x2.dtype == np.dtype(backend.DTYPE)
        assert backend.device_of(x2) == device
        for a, original in zip(active, (x, y), strict=True):
            np.testing.assert_array_equal(host(a), original.astype(backend.DTYPE))
    assert np.std(lams) > 0.1


@pytest.mark.parametrize("name", MIXES)
def test_mix_takes_the_values_of_the_batch(lunar, name):
    """Random images: mixup blends all pixels, cutmix pastes one rectangle at the same place."""
    x, marks = np.random.default_rng(6).random((N, N, 8, 10)), _marked()
    for seed in range(8):
        backend.set_seed(seed)
        shares = MIXES[name](marks, SOFT, alpha=1.0)[0]
        backend.set_seed(seed)
        actual = MIXES[name](x, SOFT, alpha=1.0)[0]
        # shares[i, j, h, w] is the weight of sample j in pixel (h, w) of result i.
        assert_image(actual, np.einsum("ijhw,jchw->ichw", shares, x))
        own = np.einsum("iihw->ihw", shares)
        if name == "mixup":
            assert np.all(np.ptp(own, axis=(1, 2)) < 1e-12)
        elif own.min() < 1:
            changed = [o for o in own if o.min() < 1]
            assert all(np.array_equal(o, changed[0]) for o in changed)
            _changed_box(changed[0][None], np.ones((1, 8, 10)))


def test_mixup_lambda_has_the_beta_distribution(lunar):
    x, y, alpha = _marked((1, 1)), SOFT, 0.4
    lams = []
    for _ in range(500):
        own = np.diag(_weights(mixup_batch(x, y, alpha=alpha)[0]))
        # All samples have the same lambda. Without a moved sample it cannot be read.
        moved = own[own < 1]
        lams += [moved[0]] if moved.size else []
    # Beta(a, a) has the mean 1/2 and the variance 1 / (4 (2a + 1)).
    std = 0.5 / np.sqrt(2 * alpha + 1)
    assert abs(np.mean(lams) - 0.5) <= 5 * std / np.sqrt(len(lams))
    assert abs(np.std(lams) - std) <= 0.05


def test_cutmix_box_area(lunar, monkeypatch):
    """The box has the share 1 - lambda of the image, if it is not cut at an edge."""
    monkeypatch.setattr(np.random, "beta", lambda a, b, size=None: 0.75)
    own = [np.diag(_weights(cutmix_batch(_marked((16, 24)), SOFT)[0])) for _ in range(60)]
    shares = np.array([1 - o.min() for o in own])
    assert shares.max() == pytest.approx(0.25)
    # The center is uniform over the image, so some boxes are cut.
    assert 0 < shares.min() < 0.25


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8])
@pytest.mark.parametrize("name", MIXES)
def test_mix_with_class_numbers(device, name, dtype):
    x = backend.xp.asarray(_marked(), dtype=backend.DTYPE)
    y = backend.xp.asarray(CLASSES, dtype=dtype)
    with pytest.raises(ValueError, match="num_classes"):
        MIXES[name](x, y, alpha=1.0)
    backend.set_seed(2)
    x2, y2 = MIXES[name](x, y, alpha=1.0, num_classes=K)
    assert_image(y2, _weights(x2) @ np.eye(K)[CLASSES], device=device, atol=1e-5)
    np.testing.assert_allclose(host(y2).sum(axis=1), 1, atol=1e-6)


@pytest.mark.parametrize("label", [-1, K])
@pytest.mark.parametrize("name", MIXES)
def test_mix_rejects_a_class_out_of_range(lunar, name, label):
    y = CLASSES.copy()
    y[2] = label
    with pytest.raises(ValueError, match=str(label)):
        MIXES[name](_marked(), y, num_classes=K)


@pytest.mark.parametrize("name", MIXES)
def test_mix_with_alpha_0_changes_nothing(lunar, name):
    x = np.random.default_rng(6).random((N, 3, 8, 10))
    for _ in range(5):
        x2, y2 = MIXES[name](x, SOFT, alpha=0)
        assert_image(x2, x)
        assert_image(y2, SOFT)


@pytest.mark.parametrize("name", MIXES)
def test_mix_with_alpha_0_does_not_spread_nan(lunar, name):
    """In the formula 0 * NaN is NaN, although the second image has no part in the result."""
    x = _marked()
    x[2, 0, 4, 5] = np.nan
    for _ in range(5):  # one permutation could leave the sample in its place
        np.testing.assert_array_equal(MIXES[name](x, SOFT, alpha=0)[0], x)


@pytest.mark.parametrize("name", MIXES)
def test_mix_with_negative_alpha(lunar, name):
    with pytest.raises(ValueError, match="alpha"):
        MIXES[name](_marked(), SOFT, alpha=-0.5)


@pytest.mark.parametrize("name", MIXES)
def test_mix_keeps_tensors_and_arrays(device, name):
    arrays = [backend.xp.asarray(a, dtype=backend.DTYPE) for a in (_marked(), SOFT)]
    for tensor_x, tensor_y in ((True, True), (True, False), (False, True)):
        x, y = arrays
        x = Tensor(x, requires_grad=False) if tensor_x else x
        y = Tensor(y, requires_grad=False) if tensor_y else y
        backend.set_seed(1)
        x2, y2 = MIXES[name](x, y)
        for out, tensor in ((x2, tensor_x), (y2, tensor_y)):
            assert isinstance(out, Tensor) == tensor
            assert not tensor or (out.device == device and not out.requires_grad)
        backend.set_seed(1)
        for out, expected in zip((x2, y2), MIXES[name](*arrays), strict=True):
            np.testing.assert_array_equal(host(out), host(expected))


@pytest.mark.parametrize(("dtype", "tensor"), [
    (np.uint8, False), (np.float32, False), (np.float64, False), (np.uint8, True),
])
@pytest.mark.parametrize("name", MIXES)
def test_mix_gives_the_backend_dtype(device, name, dtype, tensor):
    x = np.stack([image(3, 8, 10, seed=i, dtype=dtype) for i in range(N)])
    y = np.eye(K, dtype=np.int64)[CLASSES]
    active, labels = backend.xp.asarray(x), backend.xp.asarray(y, dtype=backend.DTYPE)
    if tensor:
        active = Tensor(active, dtype=dtype, requires_grad=False)
    backend.set_seed(4)
    x2 = MIXES[name](active, labels, alpha=1.0)[0]
    reference = backend.xp.asarray(scaled(x), dtype=backend.DTYPE)
    backend.set_seed(4)
    expected = MIXES[name](reference, labels, alpha=1.0)[0]
    assert_image(x2.data if tensor else x2, host(expected), device=device)


@pytest.mark.parametrize("name", MIXES)
def test_mix_rejects_other_integer_images(lunar, name):
    with pytest.raises(ValueError, match="int32"):
        MIXES[name](_marked().astype(np.int32), SOFT)


@pytest.mark.gpu
@pytest.mark.parametrize("name", MIXES)
def test_mix_has_the_same_values_on_both_devices(lunar, gpu, name):
    backend.set_dtype("float32")
    x, y = _marked().astype(np.float32), SOFT.astype(np.float32)
    backend.set_seed(9)
    expected = MIXES[name](x, y, alpha=1.0)
    # The device of the inputs decides, not the active one.
    for active, module, place in (
        (backend.use_gpu, gpu, "gpu"), (backend.use_gpu, np, "cpu"), (backend.use_cpu, gpu, "gpu"),
    ):
        active()
        backend.set_seed(9)
        actual = MIXES[name](module.asarray(x), module.asarray(y), alpha=1.0)
        for a, b in zip(actual, expected, strict=True):
            assert_image(a, b, device=place)


@pytest.mark.parametrize("name", MIXES)
def test_mix_with_integer_one_hot_labels(device, name):
    """With num_classes, integer vectors (N, K) are the same labels as the class numbers."""
    x = backend.xp.asarray(_marked(), dtype=backend.DTYPE)
    y = backend.xp.asarray(np.eye(K, dtype=np.int64)[CLASSES])
    with pytest.raises(ValueError, match="num_classes"):
        MIXES[name](x, y, alpha=1.0)
    backend.set_seed(2)
    x2, y2 = MIXES[name](x, y, alpha=1.0, num_classes=K)
    assert_image(y2, _weights(x2) @ np.eye(K)[CLASSES], device=device, atol=1e-5)


@pytest.mark.parametrize("name", MIXES)
def test_mix_of_regression_targets(lunar, name):
    """Floating-point targets (N,) have a meaningful mean, so they need no classes."""
    y = np.linspace(-3, 4, N)
    x2, y2 = MIXES[name](_marked(), y, alpha=1.0)
    assert_image(y2, _weights(x2) @ y)


@pytest.mark.parametrize("name", MIXES)
def test_mix_rejects_labels_that_do_not_match_num_classes(lunar, name):
    for y in (SOFT, np.linspace(0, 1, N), CLASSES[:, None]):
        with pytest.raises(ValueError, match="num_classes=5"):
            MIXES[name](_marked(), y, num_classes=K + 1)
