import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _circle_mask,
    _make_grid,
    _apply_color,
    _triangle_mask,
    _square_mask,
    _check_frame_geometry,
    _merge_fits,
    _resolve_wall_bounce,
    _resolve_pair_collision,
    _to_active_device,
    _check_counts,
    _check_deviations,
    _check_options,
)


def make_bouncing_shapes(
    n_sequences=500,
    seq_len=20,
    frame_size=64,
    channels=1,                    # NCHW
    n_objects_range=(2, 5),
    shapes=("circle", "square", "triangle"),
    radius_range=(5, 10),          # pixels
    speed_range=(1.0, 3.0),        # pixels per step
    background=0.0,
    noise_std=0.0,

    # events
    merge_prob=0.0,                # if >0, collisions sometimes merge (event=2)
    merge_growth=1.15,             # radius multiplier for merged object

    # outputs
    return_events=True,            # events are per transition t->t+1 (length T-1)
    return_next_frame_pairs=False,

    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Physics-lite bouncing shapes with elastic collisions.

    Returns:
      video: (N, T, C, H, W)
      optionally:
        events: (N, T-1) int64 where 0=no event, 1=collision, 2=merge
        X_next, Y_next: (N, T-1, C, H, W) for next-frame prediction

    An object moves by its velocity in every step. At a wall it stops and turns back. Two objects that
    overlap are pushed apart, and if they approach each other, they exchange the components of the
    velocity along the line of their centers (elastic collision of equal masses). At coincident
    centers the relative velocity sets the direction, falling back to the x axis at rest.
    A wall transfers the blocked part of the displacement to the other object.

    Both radius_range endpoints must be positive, finite and ordered. The maximum is
    (frame_size - 1) / 2 for one object or (frame_size - 1) / (2 + sqrt(2)) when
    two or more are possible. With multiple objects, frame_size=32 always rejects
    the default (5, 10) before sampling because the limit is about 9.08.
    A merge that would exceed the single or pair limit remains an ordinary collision
    (event 1 unless another pair merges on the same step). Both objects keep moving.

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
    _check_options("shapes", shapes, ("circle", "square", "triangle"))
    H = W = int(frame_size)
    T = int(seq_len)
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    if T < 2:
        raise ValueError("seq_len must be >= 2")
    if n_objects_range[0] < 1 or n_objects_range[1] < n_objects_range[0]:
        raise ValueError("invalid n_objects_range")

    _check_frame_geometry(radius_range, W, n_objects_range[1])
    rng = _get_rng(random_state)
    yy, xx = _make_grid(H, W, dtype=dtype)

    # simple stable palette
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
    events = np.zeros((n_sequences, T - 1), dtype=np.int64) if return_events else None

    def render_obj(img, obj):
        r = np.asarray(obj["r"], dtype=dtype)
        cy = np.asarray(obj["y"], dtype=dtype)
        cx = np.asarray(obj["x"], dtype=dtype)
        shp = obj["shape"]
        if shp == "circle":
            m = _circle_mask(yy, xx, cy, cx, r=r)
        elif shp == "square":
            m = _square_mask(yy, xx, cy, cx, r=r)
        else:
            m, _ = _triangle_mask(yy, xx, cy, cx, size=r, theta=0.0, dtype=dtype)
        return _apply_color(img, m, obj["color"])

    for n in range(n_sequences):
        n_obj = int(rng.randint(int(n_objects_range[0]), int(n_objects_range[1]) + 1))

        # init objects
        objs = []
        for k in range(n_obj):
            r = float(rng.uniform(float(radius_range[0]), float(radius_range[1])))
            # center inside bounds
            x = float(rng.uniform(r, (W - 1) - r))
            y = float(rng.uniform(r, (H - 1) - r))

            # random velocity direction + magnitude
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            spd = float(rng.uniform(float(speed_range[0]), float(speed_range[1])))
            vx = spd * math.cos(ang)
            vy = spd * math.sin(ang)

            shape = shapes[int(rng.randint(0, len(shapes)))]
            color = palette[int(rng.randint(0, len(palette)))]

            objs.append({"id": k, "x": x, "y": y, "vx": vx, "vy": vy, "r": r, "shape": shape, "color": color})

        # simulate frames
        for t in range(T):
            img = np.zeros((channels, H, W), dtype=dtype)
            if background and background != 0.0:
                img += np.asarray(float(background), dtype=dtype)

            # draw (fixed order; occlusion is stable)
            for obj in objs:
                img = render_obj(img, obj)

            if noise_std and noise_std > 0:
                img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(dtype)
            img = np.clip(img, 0.0, 1.0)

            video[n, t] = img

            if t == T - 1:
                break

            # step positions
            for obj in objs:
                obj["x"] += obj["vx"]
                obj["y"] += obj["vy"]
                obj["x"], obj["y"], obj["vx"], obj["vy"] = _resolve_wall_bounce(
                    obj["x"], obj["y"], obj["vx"], obj["vy"], obj["r"], W, H
                )

            # resolve collisions (pairwise)
            any_collision = False
            any_merge = False

            i = 0
            while i < len(objs):
                j = i + 1
                while j < len(objs):
                    hit = _resolve_pair_collision(objs[i], objs[j], W)
                    if hit:
                        any_collision = True
                        # optional merge event
                        if merge_prob and float(rng.uniform(0.0, 1.0)) < float(merge_prob):
                            # Draw first, then keep the resolved collision if growth cannot fit.
                            radius = objs[i]["r"] * float(merge_growth)
                            if not _merge_fits(objs, i, j, radius, W):
                                j += 1
                                continue
                            objs[i]["r"] = radius
                            # average velocities (very fake physics, but stable)
                            objs[i]["vx"] = 0.5 * (objs[i]["vx"] + objs[j]["vx"])
                            objs[i]["vy"] = 0.5 * (objs[i]["vy"] + objs[j]["vy"])
                            # remove j
                            objs.pop(j)
                            any_merge = True
                            continue  # don't increment j, list shifted
                    j += 1
                i += 1

            if return_events:
                if any_merge:
                    events[n, t] = 2
                elif any_collision:
                    events[n, t] = 1
                else:
                    events[n, t] = 0

    if shuffle:
        perm = rng.permutation(n_sequences)
        video = video[perm]
        if events is not None:
            events = events[perm]

    video = _to_active_device(video)
    result = (video,)
    if return_next_frame_pairs:
        result += (video[:, :-1].copy(), video[:, 1:].copy())
    if return_events:
        result += (_to_active_device(events),)
    return result if len(result) > 1 else video
