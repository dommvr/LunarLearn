"""Image helpers compared with PyTorch, NumPy and the definition of a homography."""

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation.utils import (
    _as_float_img,
    _grid_sample_chw,
    _homography_from_4pts,
    affine_chw,
    center_crop_chw,
    pad_chw,
    perspective_chw,
    resize_chw,
)
from tests.data.augmentation.checks import assert_image, image, torch_sample, torch_warp
from tests.data.dataloader.checks import host

SAMPLING = [
    pytest.param("nearest", "zeros", id="nearest-zeros"),
    pytest.param("nearest", "border", id="nearest-border"),
    pytest.param("bilinear", "border", id="bilinear-border"),
    # A neighbour outside the image must count as 0.
    pytest.param("bilinear", "zeros", id="bilinear-zeros"),
]

# Asymmetric in x and y, so a swapped axis, a transposed or an inverted matrix changes the result.
# No point lies half way between two pixels, where float32 and float64 may round differently.
MATRICES = {
    "general": [[0.813, 0.307, 1.329], [-0.451, 1.217, 2.143]],
    "shrink": [[2.113, 0.0, -3.329], [0.0, 1.717, -2.243]],
    "far_outside": [[1.0, 0.2, 40.3], [0.1, 1.0, -30.7]],
}


def _to_active(array):
    return backend.xp.asarray(array, dtype=backend.DTYPE)


@pytest.mark.parametrize(("mode", "padding"), SAMPLING)
def test_grid_sample(device, mode, padding):
    img = image(3, 6, 9)
    rng = np.random.default_rng(1)
    # Points up to 3 pixels outside the image, on a grid with another shape than the image.
    y, x = rng.uniform(-3, 8, (7, 5)), rng.uniform(-3, 11, (7, 5))
    actual = _grid_sample_chw(
        _to_active(img), _to_active(y), _to_active(x), mode=mode, padding=padding
    )
    assert_image(actual, torch_sample(img, y, x, mode, padding), device=device)


@pytest.mark.parametrize("padding", ["zeros", "border"])
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_grid_sample_at_pixels(device, mode, padding):
    """At whole coordinates every mode reads exactly one pixel."""
    img = image(2, 4, 5)
    y, x = np.mgrid[-1:5, -2:7].astype(np.float64)
    pad = ((0, 0), (1, 1), (2, 2))
    expected = np.pad(img, pad, mode="constant" if padding == "zeros" else "edge")
    actual = _grid_sample_chw(
        _to_active(img), _to_active(y), _to_active(x), mode=mode, padding=padding
    )
    assert_image(actual, expected, device=device)


@pytest.mark.xfail(strict=True, reason="K-830")
@pytest.mark.parametrize("option", ["mode", "padding"])
def test_unknown_sampling(lunar, option):
    """The helpers can be used without a transform, so they check the names on their own."""
    img, eye = image(2, 4, 5), np.eye(3)
    calls = [
        lambda **options: _grid_sample_chw(img, *np.mgrid[:4.0, :5.0], **options),
        lambda **options: affine_chw(img, eye[:2], **options),
        lambda **options: perspective_chw(img, eye, **options),
    ]
    if option == "mode":
        calls.append(lambda **options: resize_chw(img, 3, 3, **options))
    allowed = {"mode": "bilinear.*nearest", "padding": "zeros.*border"}[option]
    for call in calls:
        with pytest.raises(ValueError, match=f"^{option} must.*{allowed}.*'reflect'"):
            call(**{option: "reflect"})


@pytest.mark.parametrize("matrix", MATRICES)
@pytest.mark.parametrize("size", [None, (5, 13)], ids=["same_size", "other_size"])
@pytest.mark.parametrize(("mode", "padding"), SAMPLING[:3])
def test_affine(device, mode, padding, size, matrix):
    img, matrix = image(3, 7, 10), np.array(MATRICES[matrix])
    out_h, out_w = size or (None, None)
    actual = affine_chw(_to_active(img), _to_active(matrix), out_h, out_w, mode, padding)
    assert_image(actual, torch_warp(img, matrix, size, mode=mode, padding=padding), device=device)


@pytest.mark.parametrize("matrix", MATRICES)
def test_affine_bilinear_with_zeros(device, matrix):
    img, matrix = image(3, 7, 10), np.array(MATRICES[matrix])
    actual = affine_chw(_to_active(img), _to_active(matrix))
    assert_image(actual, torch_warp(img, matrix), device=device)


@pytest.mark.parametrize("size", [None, (6, 11)], ids=["same_size", "other_size"])
@pytest.mark.parametrize(("mode", "padding"), SAMPLING)
def test_perspective(device, mode, padding, size):
    img = image(3, 7, 10)
    matrix = np.array([[1.1, 0.2, -1.3], [-0.1, 0.9, 0.7], [0.01, -0.02, 1.0]])
    out_h, out_w = size or (None, None)
    actual = perspective_chw(_to_active(img), _to_active(matrix), out_h, out_w, mode, padding)
    assert_image(actual, torch_warp(img, matrix, size, mode=mode, padding=padding), device=device)


@pytest.mark.parametrize("size", [(6, 9), (11, 20), (4, 5), (12, 4), (1, 1)])
def test_resize_bilinear(device, size):
    import torch

    img = image(3, 6, 9)
    expected = torch.nn.functional.interpolate(
        torch.tensor(img)[None], size=size, mode="bilinear", align_corners=True
    )[0].numpy()
    assert_image(resize_chw(_to_active(img), *size), expected, device=device)


@pytest.mark.parametrize("size", [(6, 9), (9, 14), (4, 3)])
def test_resize_nearest(device, size):
    """PyTorch has no nearest mode with aligned corners, so sample its grid directly."""
    img = image(3, 6, 9)
    y, x = np.meshgrid(np.linspace(0, 5, size[0]), np.linspace(0, 8, size[1]), indexing="ij")
    actual = resize_chw(_to_active(img), *size, mode="nearest")
    assert_image(actual, torch_sample(img, y, x, "nearest", "border"), device=device)


@pytest.mark.parametrize("pad", [0, 2, (1, 2, 3, 0)], ids=str)
def test_pad(device, pad):
    img = image(2, 3, 4)
    top, bottom, left, right = (pad,) * 4 if isinstance(pad, int) else pad
    widths = ((0, 0), (top, bottom), (left, right))
    assert_image(pad_chw(_to_active(img), pad), np.pad(img, widths), device=device)
    expected = np.pad(img, widths, constant_values=0.25)
    assert_image(pad_chw(_to_active(img), pad, value=0.25), expected, device=device)


def test_center_crop(device):
    img = image(2, 7, 10)
    assert_image(center_crop_chw(_to_active(img), 3, 4), img[:, 2:5, 3:7], device=device)
    assert_image(center_crop_chw(_to_active(img), 7, 10), img, device=device)


@pytest.mark.parametrize("size", [8, pytest.param(224, id="imagenet_size")])
def test_homography_maps_the_four_points(device, size):
    """H (x, y, 1) must be proportional to (u, v, 1) for each of the four pairs of points."""
    w, h = size * 1.5 - 1, size - 1
    dst = np.array([(0, 0), (w, 0), (w, h), (0, h)])
    src = dst + np.random.default_rng(3).uniform(-0.2, 0.2, (4, 2)) * size
    matrix = host(_homography_from_4pts(dst.tolist(), src.tolist(), dtype=backend.DTYPE))
    u, v, scale = matrix.astype(np.float64) @ np.column_stack([dst, np.ones(4)]).T
    np.testing.assert_allclose(np.stack([u / scale, v / scale], axis=1), src, atol=1e-5 * size)


def test_homography_of_a_large_image_is_solved_in_float64(lunar):
    """The products x * u reach 4e6 here. In float32 the points would miss by 4e-5 pixel."""
    size = 2000
    dst = np.array([(0, 0), (size, 0), (size, size), (0, size)])
    src = dst + np.random.default_rng(3).uniform(-0.2, 0.2, (4, 2)) * size
    matrix = _homography_from_4pts(dst.tolist(), src.tolist())
    u, v, scale = matrix @ np.column_stack([dst, np.ones(4)]).T
    np.testing.assert_allclose(np.stack([u / scale, v / scale], axis=1), src, rtol=0, atol=1e-8)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32, np.float64])
def test_as_float_img(device, dtype):
    """uint8 becomes [0, 1], and every image gets the backend dtype."""
    img = image(dtype=dtype)
    expected = img / 255 if dtype == np.uint8 else img
    assert_image(_as_float_img(backend.xp.asarray(img)), expected, device=device)
