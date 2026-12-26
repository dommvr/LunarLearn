import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _make_grid,
    _lowfreq_texture,
    _draw_classification_shapes,
    _add_watermark,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_fraction,
    _check_options,
    _flip_labels,
)


def make_shapes_shortcut(
    n_samples=4000,
    image_size=32,
    channels=1,                 # NCHW output
    shape_scale=(0.25, 0.55),
    rotation=True,
    translate=0.25,
    background="lowfreq",       # "none" | "uniform" | "lowfreq"
    bg_strength=(0.0, 0.35),
    clutter=2,                  # distractors (not labeled)
    clutter_scale=(0.08, 0.20),
    noise_std=0.05,

    # shortcut controls
    p_shortcut=0.90,            # watermark matches class with this probability
    watermark_size=6,           # pixels
    watermark_intensity=(0.6, 1.0),
    watermark_corners=("tl", "tr", "bl"),  # one corner per class (3 classes)

    flip_y=0.0,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Shortcut dataset: shapes classification + spurious corner watermark correlated with class.

    Labels:
      0 circle, 1 square, 2 triangle
    Returns:
      X: (N, C, H, W) in [0,1]
      y: (N,) int64

    A later shape covers an earlier one, so clutter can hide a part of the main shape. flip_y gives a
    wrong label to this share of the images after they get their shape and watermark.

    The "lowfreq" texture consists of whole blocks. If the block size does not divide image_size, a
    strip at the bottom and at the right has no texture and stays black.

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, channels other than 1 or 3,
            an unknown background or corner, a number of corners other than 3, or flip_y outside
            [0, 1].
            Also raised if the main shape or a distractor covers no pixel in 100 attempts
            before occlusion. Increase image_size or the corresponding scale.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(noise_std=noise_std)
    _check_options("background", [background], ("none", "uniform", "lowfreq"))
    _check_fraction(flip_y=flip_y)
    _check_options("watermark_corners", watermark_corners, ("tl", "tr", "bl", "br"))
    H = W = int(image_size)
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    if len(watermark_corners) != 3:
        raise ValueError("watermark_corners must have length 3 for 3 classes")

    rng = _get_rng(random_state)
    yy, xx = _make_grid(H, W, dtype=dtype)

    y = rng.randint(0, 3, size=(n_samples,), dtype=np.int64)

    # Draw each image from the true class. Only the returned label is noisy.
    drawn = y
    y = _flip_labels(y.copy(), n_classes=3, flip_y=flip_y, rng=rng)

    X = np.zeros((n_samples, channels, H, W), dtype=dtype)

    for i in range(n_samples):
        img = np.zeros((channels, H, W), dtype=dtype)

        # Background
        if background == "uniform":
            bg = float(rng.uniform(bg_strength[0], bg_strength[1]))
            img += np.asarray(bg, dtype=dtype)
        elif background == "lowfreq":
            tex = _lowfreq_texture(rng, H, W, dtype=dtype, block=max(2, H // 8))
            bg0 = float(rng.uniform(bg_strength[0], bg_strength[1]))
            img += (np.asarray(bg0, dtype=dtype) * tex)[None, :, :]

        label = int(drawn[i])
        _draw_classification_shapes(
            img, yy, xx, rng, label, shape_scale, translate, rotation, clutter, clutter_scale
        )

        # Shortcut watermark
        correct_corner = watermark_corners[label]
        if float(rng.uniform(0.0, 1.0)) < float(p_shortcut):
            corner = correct_corner
        else:
            # wrong corner: pick one of the other class corners
            other = [c for c in watermark_corners if c != correct_corner]
            corner = other[int(rng.randint(0, len(other)))]

        inten = float(rng.uniform(float(watermark_intensity[0]), float(watermark_intensity[1])))
        img = _add_watermark(img, corner=corner, size=watermark_size, intensity=inten, channels=channels)

        # Pixel noise
        if noise_std and noise_std > 0:
            img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(dtype)

        img = np.clip(img, 0.0, 1.0)
        X[i] = img

    if shuffle:
        perm = rng.permutation(n_samples)
        X = X[perm]
        y = y[perm]

    return _to_active_device((X.astype(dtype), y))
