import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _circle_mask,
    _make_grid,
    _apply_color,
    _bbox_from_center,
    _square_mask,
    _check_frame_geometry,
    _resolve_wall_bounce,
    _resolve_pair_collision,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_options,
    _triangle_mask,
    _bbox_from_vertices,
)


def make_bouncing_shapes_tracking(
    n_sequences=200,
    seq_len=30,
    frame_size=64,
    channels=1,               # NCHW
    n_objects=5,              # fixed K for tracking
    shapes=("circle", "square"),
    radius_range=(5, 10),
    speed_range=(1.0, 3.0),
    background=0.0,
    noise_std=0.0,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Returns:
      video: (N,T,C,H,W)
      boxes: (N,T,K,4) xyxy
      track_ids: (K,) int64
      visible: (N,T,K) int64 (1 for all here)

    An object moves by its velocity in every step. At a wall it stops and turns back. Two objects that
    overlap are pushed apart, and if they approach each other, they exchange the components of the
    velocity along the line of their centers (elastic collision of equal masses). At coincident
    centers the relative velocity sets the direction, falling back to the x axis at rest.
    A wall transfers the blocked part of the displacement to the other object.

    With r drawn from radius_range, a circle has the radius r, and the corners of a square or a
    triangle lie at the distance r from the center. The box is the smallest one around the shape.

    Both radius_range endpoints must be positive, finite and ordered. The maximum is
    (frame_size - 1) / 2 for one object or (frame_size - 1) / (2 + sqrt(2)) when
    two or more are possible. With multiple objects, frame_size=32 always rejects
    the default (5, 10) before sampling because the limit is about 9.08.

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of sequences, frames or objects, a negative noise_std,
            channels other than 1 or 3, an unknown shape, or an invalid radius_range.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_sequences=n_sequences)
    _check_deviations(noise_std=noise_std)
    _check_counts(seq_len=seq_len)
    _check_options("shapes", shapes, ("circle", "square", "triangle"))
    H = W = int(frame_size)
    T = int(seq_len)
    K = int(n_objects)
    if K < 1:
        raise ValueError("n_objects must be >= 1")
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")

    _check_frame_geometry(radius_range, W, K)
    rng = _get_rng(random_state)
    yy, xx = _make_grid(H, W, dtype=dtype)

    if channels == 1:
        palette = [np.asarray([0.75], dtype=dtype), np.asarray([0.95], dtype=dtype), np.asarray([0.55], dtype=dtype)]
    else:
        palette = [
            np.asarray([1.0, 0.2, 0.2], dtype=dtype),
            np.asarray([0.2, 1.0, 0.2], dtype=dtype),
            np.asarray([0.2, 0.3, 1.0], dtype=dtype),
            np.asarray([1.0, 1.0, 0.2], dtype=dtype),
        ]

    video = np.zeros((n_sequences, T, channels, H, W), dtype=dtype)
    boxes = np.zeros((n_sequences, T, K, 4), dtype=dtype)
    visible = np.ones((n_sequences, T, K), dtype=np.int64)
    track_ids = np.arange(K, dtype=np.int64)

    def render_obj(img, obj):
        r = np.asarray(obj["r"], dtype=dtype)
        cy = np.asarray(obj["y"], dtype=dtype)
        cx = np.asarray(obj["x"], dtype=dtype)
        if obj["shape"] == "circle":
            m = _circle_mask(yy, xx, cy, cx, r=r)
            box = _bbox_from_center(obj["x"], obj["y"], obj["r"], W, H, dtype)
        elif obj["shape"] == "square":
            m = _square_mask(yy, xx, cy, cx, r=r)
            # The corners lie at the distance r, so half of the side is r / sqrt(2).
            box = _bbox_from_center(obj["x"], obj["y"], obj["r"] / math.sqrt(2.0), W, H, dtype)
        else:
            m, V = _triangle_mask(yy, xx, cy, cx, size=r, theta=0.0, dtype=dtype)
            box = _bbox_from_vertices(V, W, H, dtype)
        return _apply_color(img, m, obj["color"]), box

    for n in range(n_sequences):
        objs = []
        for k in range(K):
            r = float(rng.uniform(float(radius_range[0]), float(radius_range[1])))
            x = float(rng.uniform(r, (W - 1) - r))
            y = float(rng.uniform(r, (H - 1) - r))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            spd = float(rng.uniform(float(speed_range[0]), float(speed_range[1])))
            vx = spd * math.cos(ang)
            vy = spd * math.sin(ang)
            shape = shapes[int(rng.randint(0, len(shapes)))]
            color = palette[int(rng.randint(0, len(palette)))]
            objs.append({"id": k, "x": x, "y": y, "vx": vx, "vy": vy, "r": r, "shape": shape, "color": color})

        for t in range(T):
            img = np.zeros((channels, H, W), dtype=dtype)
            if background and background != 0.0:
                img += np.asarray(float(background), dtype=dtype)

            for obj in objs:
                img, boxes[n, t, obj["id"]] = render_obj(img, obj)

            if noise_std and noise_std > 0:
                img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(dtype)
            video[n, t] = np.clip(img, 0.0, 1.0)

            if t == T - 1:
                break

            # step
            for obj in objs:
                obj["x"] += obj["vx"]
                obj["y"] += obj["vy"]
                obj["x"], obj["y"], obj["vx"], obj["vy"] = _resolve_wall_bounce(
                    obj["x"], obj["y"], obj["vx"], obj["vy"], obj["r"], W, H
                )

            # collisions
            for i in range(K):
                for j in range(i + 1, K):
                    _resolve_pair_collision(objs[i], objs[j], W)

    if shuffle:
        perm = rng.permutation(n_sequences)
        video = video[perm]
        boxes = boxes[perm]
        visible = visible[perm]

    return _to_active_device((video.astype(dtype), boxes.astype(dtype), track_ids, visible))
