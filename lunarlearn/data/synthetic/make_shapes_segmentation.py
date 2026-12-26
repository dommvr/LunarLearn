import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _make_grid,
    _lowfreq_texture,
    _apply_color,
    _circle_mask,
    _rotated_rect_mask,
    _bbox_from_circle,
    _bbox_from_rotated_square,
    _triangle_mask_and_bbox,
    _iou_xyxy,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_options,
)


def make_shapes_segmentation(
    n_samples=1000,
    image_size=64,
    channels=1,                 # NCHW
    min_objects=1,
    max_objects=5,
    shape_scale=(0.12, 0.32),
    rotation=True,
    background="lowfreq",
    bg_strength=(0.0, 0.30),
    noise_std=0.03,
    overlap=True,               # if False, tries to reduce overlap
    max_tries=100,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Semantic segmentation:
      mask values:
        0 background
        1 circle
        2 square
        3 triangle

    Output per sample:
      {"image": (C,H,W), "mask": (H,W) int64}
    Returns: list of dicts (variable content per sample is easy this way)

    A later shape covers an earlier one in the image and in the mask.

    The "lowfreq" texture consists of whole blocks. If the block size does not divide image_size, a
    strip at the bottom and at the right has no texture and stays black.

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, channels other than 1 or 3,
            a wrong min_objects or max_objects, or an unknown background.
            Also raised if no pixel is covered in max_tries attempts before occlusion.
            Objects rejected by the overlap constraint may still be skipped.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(noise_std=noise_std)
    _check_options("background", [background], ("none", "uniform", "lowfreq"))
    if min_objects < 0 or max_objects < min_objects:
        raise ValueError(f"min_objects must be in [0, max_objects], got {min_objects} and {max_objects}")
    H = W = int(image_size)
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    rng = _get_rng(random_state)
    yy, xx = _make_grid(H, W, dtype=dtype)

    min_dim = float(min(H, W))
    s_lo = float(shape_scale[0]) * min_dim
    s_hi = float(shape_scale[1]) * min_dim

    samples = []

    for _ in range(n_samples):
        img = np.zeros((channels, H, W), dtype=dtype)
        mask_out = np.zeros((H, W), dtype=np.int64)

        # background
        if background == "uniform":
            bg = float(rng.uniform(bg_strength[0], bg_strength[1]))
            img += np.asarray(bg, dtype=dtype)
        elif background == "lowfreq":
            tex = _lowfreq_texture(rng, H, W, dtype=dtype, block=max(2, H // 10))
            bg0 = float(rng.uniform(bg_strength[0], bg_strength[1]))
            img += (np.asarray(bg0, dtype=dtype) * tex)[None, :, :]

        n_obj = int(rng.randint(int(min_objects), int(max_objects) + 1))

        placed_boxes = []

        # draw objects in random order; last drawn wins in both image + mask (occlusion)
        for _k in range(n_obj):
            rejected_by_iou = False
            for _t in range(int(max_tries)):
                label = int(rng.randint(0, 3))
                size = float(rng.uniform(s_lo, s_hi))
                theta = float(rng.uniform(0.0, 2.0 * math.pi)) if rotation else 0.0

                pad = size * 0.7 + 1.0
                cx = float(rng.uniform(pad, W - 1.0 - pad))
                cy = float(rng.uniform(pad, H - 1.0 - pad))

                if label == 0:
                    r = size * 0.5
                    shape_mask = _circle_mask(yy, xx, cy, cx, r=r)
                    box = _bbox_from_circle(cx, cy, r, W, H, dtype)
                elif label == 1:
                    half = size * 0.5
                    shape_mask = _rotated_rect_mask(yy, xx, cy, cx, half_h=half, half_w=half, theta=theta)
                    box = _bbox_from_rotated_square(cx, cy, half, theta, W, H, dtype)
                else:
                    shape_mask, box = _triangle_mask_and_bbox(yy, xx, cy, cx, size=size * 0.6, theta=theta, W=W, H=H, dtype=dtype)

                if size <= 0 or not shape_mask.any():
                    continue

                if not overlap and placed_boxes:
                    # crude "avoid overlap": reject if IoU too high
                    ious = [float(_iou_xyxy(box, b, dtype)) for b in placed_boxes]
                    if max(ious) > 0.05:
                        rejected_by_iou = True
                        continue

                placed_boxes.append(box)

                # draw color
                if channels == 1:
                    color = np.asarray([float(rng.uniform(0.55, 1.0))], dtype=dtype)
                else:
                    color = rng.uniform(0.35, 1.0, size=(3,)).astype(dtype)

                img = _apply_color(img, shape_mask, color)

                # semantic mask: 1..3
                cls_id = int(label + 1)
                mask_out = np.where(shape_mask, np.asarray(cls_id, dtype=np.int64), mask_out)

                break  # placed this object
            else:
                # A nonempty placement may still be optional under the IoU policy.
                if not rejected_by_iou:
                    raise ValueError(
                        f"No pixels after {max_tries} attempts at image_size={H}, shape_scale={shape_scale}"
                    )

        if noise_std and noise_std > 0:
            img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(dtype)

        img = np.clip(img, 0.0, 1.0)
        samples.append({"image": img.astype(dtype), "mask": mask_out})

    if shuffle:
        perm = _get_rng(random_state).permutation(len(samples))
        samples = [samples[i] for i in perm.tolist()]

    return _to_active_device(samples)
