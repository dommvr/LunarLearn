"""Images and PyTorch references shared by the image augmentation tests."""

import numpy as np

from lunarlearn.core.backend import backend
from tests.data.dataloader.checks import host


def image(channels=3, height=12, width=16, seed=0, dtype=np.float64):
    """Return a random image: uint8 in 0..255 or floating point in [0, 1)."""
    rng = np.random.default_rng(seed)
    shape = (channels, height, width)
    if np.issubdtype(dtype, np.floating):
        return rng.random(shape).astype(dtype)
    return rng.integers(0, 256, shape).astype(dtype)


def coordinates(height, width):
    """Return an image with x in channel 0 and y in channel 1, so a warp shows where it reads."""
    y, x = np.mgrid[:height, :width]
    return np.stack([x, y]).astype(np.float64)


def scaled(img):
    """Return the image as NumPy float64, with uint8 divided by 255."""
    img = host(img)
    return img / 255 if img.dtype == np.uint8 else img.astype(np.float64)


def assert_image(actual, expected, *, device=None, atol=None):
    """Compare values, and with a device also the backend dtype and the place of the result."""
    if device is not None:
        assert backend.device_of(actual) == device
        assert actual.dtype == np.dtype(backend.DTYPE)
    actual = host(actual)
    if atol is None:
        atol = 1e-10 if actual.dtype == np.float64 else 2e-5
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def matches(actual, expected, atol=1e-6):
    actual = host(actual)
    return actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=atol)


def assert_both_ends(actual, expected):
    """
    Compare the results for the two ends of a symmetric range with two references.

    The range is the same in both directions and no docstring says which sign turns or moves
    the image which way, so both orders are accepted.
    """
    assert any(
        matches(actual[0], a) and matches(actual[1], b)
        for a, b in (expected, expected[::-1])
    )


def around_center(linear, height, width, shift=(0.0, 0.0)):
    """Return the 2x3 matrix of in = c + linear @ (out - c) + shift, for points (x, y)."""
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    linear = np.asarray(linear, dtype=np.float64)
    return np.column_stack([linear, center - linear @ center + np.asarray(shift)])


def torch_sample(img, y, x, mode="bilinear", padding="zeros"):
    """Sample a (C, H, W) image at pixel coordinates with torch.nn.functional.grid_sample."""
    import torch

    height, width = img.shape[1:]
    grid = np.stack([2 * x / (width - 1) - 1, 2 * y / (height - 1) - 1], axis=-1)
    out = torch.nn.functional.grid_sample(
        torch.tensor(np.asarray(img, dtype=np.float64))[None],
        torch.tensor(grid)[None],
        mode=mode,
        padding_mode=padding,
        align_corners=True,
    )
    return out[0].numpy()


def torch_warp(img, matrix, size=None, **options):
    """Warp an image with a 2x3 or 3x3 matrix that maps output pixels (x, y) to input ones."""
    height, width = size or img.shape[1:]
    y, x = np.mgrid[:height, :width].astype(np.float64)
    points = matrix @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    if len(points) == 3:
        points = points[:2] / points[2]
    x_in, y_in = points.reshape(2, height, width)
    return torch_sample(img, y_in, x_in, **options)


def torch_blur(img, kernel, axes=(1, 2)):
    """
    Convolve each channel along the given axes, with "reflect" padding.

    PyTorch pads only by less than the size of the image. For a larger kernel the reflection
    goes on back and forth (period 2(n - 1)), as in np.pad, and an axis with one pixel repeats
    it. Every padded value is then a pixel of the image, so a constant image stays constant.
    """
    import torch

    functional = torch.nn.functional
    out = torch.tensor(np.asarray(img, dtype=np.float64))[:, None]  # (C, 1, H, W)
    radius = len(kernel) // 2
    for axis in axes:
        size = img.shape[axis]
        pad = [(0, 0)] * 4
        pad[axis + 1] = (radius, radius)
        padded = torch.tensor(np.pad(out.numpy(), pad, mode="reflect"))
        if radius < size:
            sides = (0, 0, radius, radius) if axis == 1 else (radius, radius, 0, 0)
            assert torch.equal(padded, functional.pad(out, sides, mode="reflect"))
        shape = (1, 1, -1, 1) if axis == 1 else (1, 1, 1, -1)
        out = functional.conv2d(padded, torch.tensor(kernel, dtype=torch.float64).reshape(shape))
    return out[:, 0].numpy()


def gaussian_kernel(sigma):
    """Return exp(-x^2 / (2 sigma^2)) for |x| <= int(3 sigma), normalized to the sum 1."""
    x = np.arange(-max(1, int(3 * sigma)), max(1, int(3 * sigma)) + 1)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()
