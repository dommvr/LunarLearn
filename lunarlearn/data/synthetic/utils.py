import math

import numpy as np

import lunarlearn.core.backend.backend as backend


# =============================================================================
# Random numbers and devices. The generators compute in NumPy, so a seed gives
# the same data on CPU and GPU, and only the finished arrays go to the device.
# =============================================================================
def _get_rng(random_state):
    """Return a new NumPy generator with the seed random_state, or backend.SEED for None."""
    if random_state is None:
        random_state = backend.SEED
    return np.random.RandomState(int(random_state))


def _to_active_device(result):
    """
    Move every array in nested tuples, lists and dicts to the active device.

    Strings and None stay as they are. On the CPU the arrays are not copied.
    """
    if isinstance(result, np.ndarray):
        return backend.to_device(result, backend.get_device())
    if isinstance(result, dict):
        return {key: _to_active_device(value) for key, value in result.items()}
    if isinstance(result, (tuple, list)):
        return type(result)(_to_active_device(value) for value in result)
    return result


# =============================================================================
# Checks of arguments. Each one names the argument and shows its value.
# "not value >= limit" is also true for NaN.
# =============================================================================
def _check_counts(minimum=1, **counts):
    """Raise ValueError if a named number of objects is smaller than minimum."""
    for name, value in counts.items():
        if not value >= minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _check_deviations(**deviations):
    """Raise ValueError if a named standard deviation is negative. None means no noise."""
    for name, value in deviations.items():
        if value is not None and not value >= 0:
            raise ValueError(f"{name} must be >= 0, got {value}")


def _check_fraction(**fractions):
    """Raise ValueError if a named share of the samples is outside [0, 1]. None means 0."""
    for name, value in fractions.items():
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be in the range [0, 1], got {value}")


def _check_options(name, values, allowed):
    """Raise ValueError if one of the values is not among the allowed names."""
    for value in values:
        if value not in allowed:
            raise ValueError(f"{name} must be chosen from {', '.join(allowed)}, got {value!r}")


def _normalize_weights(weights, n_classes, name="class_weights"):
    """Divide the weights by their sum. None stays None."""
    if weights is None:
        return None
    if len(weights) != n_classes:
        raise ValueError(f"{name} must have length {n_classes}, got {len(weights)}")
    if not all(w >= 0 for w in weights):
        raise ValueError(f"{name} must not be negative, got {weights}")
    s = float(sum(weights))
    if s <= 0:
        raise ValueError(f"{name} must sum to a positive number, got {weights}")
    return [w / s for w in weights]


def _allocate_counts(n_samples, weights):
    """
    Allocate integer counts summing to n_samples according to weights.
    """
    n_classes = len(weights)
    raw = [w * n_samples for w in weights]
    counts = [int(x) for x in raw]
    rem = n_samples - sum(counts)

    # distribute remainder to largest fractional parts
    fracs = [(raw[i] - counts[i], i) for i in range(n_classes)]
    fracs.sort(reverse=True)
    for k in range(rem):
        counts[fracs[k][1]] += 1
    return counts


def _flip_labels(y, n_classes, flip_y, rng):
    """Flip a fraction of labels to a random *different* class."""
    if flip_y is None or flip_y <= 0:
        return y
    n = int(round(float(flip_y) * y.shape[0]))
    if n <= 0:
        return y

    idx = rng.choice(y.shape[0], size=(n,), replace=False)
    new_y = rng.randint(0, n_classes, size=(n,), dtype=np.int64)

    same = new_y == y[idx]
    if np.any(same):
        new_y[same] = (new_y[same] + 1) % n_classes

    y[idx] = new_y
    return y


def _sample_values(rng, k, distribution, dtype, nonnegative=True):
    """
    Generate positive-ish values to mimic counts/TF-IDF.
    """
    if distribution == "poisson":
        # integer-ish counts (>=0)
        v = rng.poisson(lam=1.0, size=(k,)).astype(dtype)
    elif distribution == "exponential":
        v = rng.exponential(scale=1.0, size=(k,)).astype(dtype)
    elif distribution == "lognormal":
        v = rng.lognormal(mean=0.0, sigma=1.0, size=(k,)).astype(dtype)
    elif distribution == "normal":
        v = rng.normal(loc=0.0, scale=1.0, size=(k,)).astype(dtype)
    else:
        raise ValueError("distribution must be one of: poisson, exponential, lognormal, normal")

    if nonnegative:
        v = np.maximum(v, np.asarray(0, dtype=dtype))
    return v


def _make_grid(H, W, dtype):
    ys = np.arange(H, dtype=dtype)
    xs = np.arange(W, dtype=dtype)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")  # (H,W), (H,W)
    return yy, xx


def _lowfreq_texture(rng, H, W, dtype, block=8):
    """
    Blocky low-frequency noise texture in [0,1].

    Only whole blocks are drawn: if block does not divide H or W, the last rows or columns stay 0.
    """
    block = int(block)
    block = max(1, block)

    h0 = max(1, H // block)
    w0 = max(1, W // block)
    small = rng.uniform(0.0, 1.0, size=(h0, w0)).astype(dtype)

    # Upsample by repeat (nearest)
    tex = np.repeat(np.repeat(small, block, axis=0), block, axis=1)
    # Crop/pad to exact size
    tex = tex[:H, :W]
    if tex.shape[0] < H or tex.shape[1] < W:
        out = np.zeros((H, W), dtype=dtype)
        out[: tex.shape[0], : tex.shape[1]] = tex
        tex = out
    return tex


def _apply_color(img, mask, color):
    """Paint the pixels of a shape in place. A later shape covers the earlier ones."""
    # img: (C,H,W), mask: (H,W) bool, color: (C,)
    np.copyto(img, color[:, None, None], where=mask)
    return img


def _circle_mask(yy, xx, cy, cx, r):
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= (r ** 2)


def _rotated_rect_mask(yy, xx, cy, cx, half_h, half_w, theta):
    """
    Rotated rectangle centered at (cy,cx).
    half_h, half_w: half sizes in pixels.
    theta: radians.
    """
    s = np.sin(theta)
    c = np.cos(theta)

    y = yy - cy
    x = xx - cx

    # Rotate points into rectangle frame by -theta
    xr = c * x + s * y
    yr = -s * x + c * y

    return (np.abs(xr) <= half_w) & (np.abs(yr) <= half_h)


def _point_in_triangle_mask(yy, xx, v0, v1, v2):
    """
    Half-plane test for triangle.
    v0,v1,v2 are (y,x) float coords.
    """
    y = yy
    x = xx

    y0, x0 = v0
    y1, x1 = v1
    y2, x2 = v2

    # Compute signed areas (cross products)
    def edge_fn(ya, xa, yb, xb, yp, xp_):
        return (xp_ - xa) * (yb - ya) - (yp - ya) * (xb - xa)

    # Zero signed area after rounding makes the edge tests accept a line or the entire grid.
    if edge_fn(y0, x0, y1, x1, y2, x2) == 0:
        return np.zeros_like(yy, dtype=bool)

    e0 = edge_fn(y0, x0, y1, x1, y, x)
    e1 = edge_fn(y1, x1, y2, x2, y, x)
    e2 = edge_fn(y2, x2, y0, x0, y, x)

    # Inside if all non-negative or all non-positive
    has_neg = (e0 < 0) | (e1 < 0) | (e2 < 0)
    has_pos = (e0 > 0) | (e1 > 0) | (e2 > 0)
    return ~(has_neg & has_pos)


def _triangle_vertices(cy, cx, size, theta, dtype):
    # Equilateral triangle around center. Returns (3,2) as (y,x).
    angles = np.asarray([math.pi / 2, 7 * math.pi / 6, 11 * math.pi / 6], dtype=dtype) + theta
    vy = cy + size * np.sin(angles)
    vx = cx + size * np.cos(angles)
    return np.stack([vy, vx], axis=1)  # (3,2)


def _triangle_mask(yy, xx, cy, cx, size, theta, dtype):
    """
    Equilateral triangle with the corners at the distance size from (cy, cx), turned by theta.

    Returns the mask (H, W) and the corners (3, 2) as (y, x).
    """
    V = _triangle_vertices(cy, cx, size, theta, dtype)
    return _point_in_triangle_mask(yy, xx, V[0], V[1], V[2]), V


def _clipped_box(x1, y1, x2, y2, W, H, dtype):
    """Return the box (x1, y1, x2, y2) cut to the image, shape (4,)."""
    box = np.asarray([x1, y1, x2, y2], dtype=dtype)
    return np.clip(box, 0, np.asarray([W - 1, H - 1, W - 1, H - 1], dtype=dtype))


def _triangle_mask_and_bbox(yy, xx, cy, cx, size, theta, W, H, dtype):
    mask, V = _triangle_mask(yy, xx, cy, cx, size, theta, dtype)
    return mask, _bbox_from_vertices(V, W, H, dtype)


def _bbox_from_circle(cx, cy, r, W, H, dtype):
    return _bbox_from_center(cx, cy, r, W, H, dtype)


def _bbox_from_rotated_square(cx, cy, half, theta, W, H, dtype):
    # corners around origin then rotate
    pts = np.asarray(
        [[-half, -half], [-half, half], [half, half], [half, -half]],
        dtype=dtype
    )  # (4,2) in (x,y)
    s = np.sin(theta)
    c = np.cos(theta)
    x = pts[:, 0]
    y = pts[:, 1]
    xs = c * x - s * y + cx
    ys = s * x + c * y + cy
    return _clipped_box(xs.min(), ys.min(), xs.max(), ys.max(), W, H, dtype)


def _bbox_from_vertices(V_yx, W, H, dtype):
    ys = V_yx[:, 0]
    xs = V_yx[:, 1]
    return _clipped_box(xs.min(), ys.min(), xs.max(), ys.max(), W, H, dtype)


def _bbox_from_center(cx, cy, r, W, H, dtype):
    """Box of a shape that reaches r pixels from its center to every side."""
    return _clipped_box(cx - r, cy - r, cx + r, cy + r, W, H, dtype)


def _draw_classification_shapes(img, yy, xx, rng, label, shape_scale, translate, rotation,
                                clutter, clutter_scale):
    """Paint the labeled shape and then the distractors, each covering at least one pixel."""
    channels, height, width = img.shape
    dim = min(height, width)
    shift = float(translate) * dim
    for index in range(1 + max(0, int(clutter))):
        main = index == 0
        scale = shape_scale if main else clutter_scale
        for _ in range(100):
            if main:
                cy = (height - 1) / 2 + float(rng.uniform(-shift, shift))
                cx = (width - 1) / 2 + float(rng.uniform(-shift, shift))
            else:
                cy = float(rng.uniform(0, height - 1))
                cx = float(rng.uniform(0, width - 1))
            size = float(rng.uniform(float(scale[0]) * dim, float(scale[1]) * dim))
            theta = float(rng.uniform(0, 2 * math.pi)) if rotation or not main else 0.0

            # Keep the original draw order: color precedes the distractor's class.
            if channels == 1:
                bounds = (0.6, 1.0) if main else (0.2, 0.8)
                color = np.asarray([rng.uniform(*bounds)], dtype=img.dtype)
            else:
                bounds = (0.4, 1.0) if main else (0.1, 0.9)
                color = rng.uniform(*bounds, size=(3,)).astype(img.dtype)

            kind = label if main else int(rng.randint(0, 3))
            if kind == 0:
                mask = _circle_mask(yy, xx, cy, cx, r=size * 0.5)
            elif kind == 1:
                half = size * 0.5
                mask = _rotated_rect_mask(yy, xx, cy, cx, half, half, theta)
            else:
                mask, _ = _triangle_mask(yy, xx, cy, cx, size * 0.6, theta, img.dtype)

            # A small figure can fall between all pixel centers. Keep its true
            # class when retrying, even if the returned label has been flipped.
            if size > 0 and mask.any():
                _apply_color(img, mask, color)
                break
        else:
            name = "shape_scale" if main else "clutter_scale"
            raise ValueError(f"No pixels after 100 attempts at image_size={dim}, {name}={scale}")


def _add_watermark(img, corner, size, intensity, channels):
    # img: (C,H,W)
    C, H, W = img.shape
    s = int(size)
    s = max(1, min(s, H, W))

    if corner == "tl":
        y0, x0 = 0, 0
    elif corner == "tr":
        y0, x0 = 0, W - s
    elif corner == "bl":
        y0, x0 = H - s, 0
    elif corner == "br":
        y0, x0 = H - s, W - s
    else:
        raise ValueError("corner must be one of: tl,tr,bl,br")

    if channels == 1:
        val = np.asarray([intensity], dtype=img.dtype)
    else:
        # subtle RGB-ish watermark
        val = np.asarray([intensity, intensity * 0.7, intensity * 0.4], dtype=img.dtype)

    for c in range(C):
        patch = img[c, y0:y0+s, x0:x0+s]
        patch[:] = np.maximum(patch, val[c])
        img[c, y0:y0+s, x0:x0+s] = patch

    return img


def _iou_xyxy(a, b, dtype):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih
    area_a = np.maximum(ax2 - ax1, 0.0) * np.maximum(ay2 - ay1, 0.0)
    area_b = np.maximum(bx2 - bx1, 0.0) * np.maximum(by2 - by1, 0.0)
    return inter / (area_a + area_b - inter + np.asarray(1e-12, dtype=dtype))


def _upsample_repeat(x, block, H, W):
    # x: (h0, w0) -> nearest upsample by repeat -> crop/pad to (H,W)
    tex = np.repeat(np.repeat(x, block, axis=0), block, axis=1)
    tex = tex[:H, :W]
    if tex.shape[0] < H or tex.shape[1] < W:
        out = np.zeros((H, W), dtype=tex.dtype)
        out[: tex.shape[0], : tex.shape[1]] = tex
        tex = out
    return tex


def _normalize01(x, dtype):
    eps = np.asarray(1e-12, dtype=dtype)
    mn = np.min(x)
    mx = np.max(x)
    return (x - mn) / (mx - mn + eps)


def _box_blur2d(img2d, iters=1):
    # Simple 3x3 box blur repeated iters times.
    out = img2d
    for _ in range(int(iters)):
        H, W = out.shape
        tmp = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = (
            tmp[0:H,   0:W]   + tmp[0:H,   1:W+1]   + tmp[0:H,   2:W+2] +
            tmp[1:H+1, 0:W]   + tmp[1:H+1, 1:W+1]   + tmp[1:H+1, 2:W+2] +
            tmp[2:H+2, 0:W]   + tmp[2:H+2, 1:W+1]   + tmp[2:H+2, 2:W+2]
        ) / 9.0
    return out


def _render_checkerboard(rng, H, W, dtype, n_squares=None):
    if n_squares is None:
        n_squares = int(rng.randint(2, 10))
    yy, xx = _make_grid(H, W, dtype)
    # Normalize to [0,1)
    yn = yy / np.asarray(max(H - 1, 1), dtype=dtype)
    xn = xx / np.asarray(max(W - 1, 1), dtype=dtype)
    yn = np.clip(yn, 0.0, 1.0 - np.finfo(dtype).eps)
    xn = np.clip(xn, 0.0, 1.0 - np.finfo(dtype).eps)
    i = np.floor(xn * n_squares).astype(np.int64)
    j = np.floor(yn * n_squares).astype(np.int64)
    pat = ((i + j) % 2).astype(dtype)
    return pat


def _render_stripes(rng, H, W, dtype):
    yy, xx = _make_grid(H, W, dtype)
    yn = yy / np.asarray(max(H - 1, 1), dtype=dtype)
    xn = xx / np.asarray(max(W - 1, 1), dtype=dtype)
    yn = np.clip(yn, 0.0, 1.0 - np.finfo(dtype).eps)
    xn = np.clip(xn, 0.0, 1.0 - np.finfo(dtype).eps)

    ori = int(rng.randint(0, 4))  # 0=h, 1=v, 2=anti-diagonal, 3=main diagonal
    if ori == 0:
        t = yn
    elif ori == 1:
        t = xn
    elif ori == 2:
        t = 0.5 * (xn + yn)
    else:
        t = 0.5 * (xn - yn) + 0.5

    freq = int(rng.randint(2, 16))                  # periods
    duty = float(rng.uniform(0.15, 0.85))           # thickness as duty cycle
    phase = float(rng.uniform(0.0, 1.0))            # phase jitter

    frac = (np.asarray(freq, dtype=dtype) * t + np.asarray(phase, dtype=dtype)) % np.asarray(1.0, dtype=dtype)
    pat = (frac < np.asarray(duty, dtype=dtype)).astype(dtype)
    return pat


def _render_gradient(rng, H, W, dtype):
    yy, xx = _make_grid(H, W, dtype)
    yn = yy / np.asarray(max(H - 1, 1), dtype=dtype)
    xn = xx / np.asarray(max(W - 1, 1), dtype=dtype)

    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    dx = math.cos(angle)
    dy = math.sin(angle)

    g = np.asarray(dx, dtype=dtype) * xn + np.asarray(dy, dtype=dtype) * yn
    g = _normalize01(g, dtype)

    # Optional nonlinearity so it’s not always boring
    p = float(rng.uniform(0.6, 2.0))
    g = np.power(g, np.asarray(p, dtype=dtype))
    return g


def _render_perlin_like_blobs(rng, H, W, dtype, octaves=4, base_block=None, blur_iters=1):
    """
    Perlin-ish blobs: sum of multi-scale random grids, upsampled with nearest, then blurred.
    Not true Perlin, but it looks like natural-ish texture and is cheap.
    """
    if base_block is None:
        base_block = max(2, H // 16)

    tex = np.zeros((H, W), dtype=dtype)
    amp = 1.0
    total_amp = 0.0

    block = int(base_block)
    for _ in range(int(octaves)):
        h0 = max(1, H // block)
        w0 = max(1, W // block)
        small = rng.uniform(0.0, 1.0, size=(h0, w0)).astype(dtype)
        up = _upsample_repeat(small, block, H, W)
        tex = tex + np.asarray(amp, dtype=dtype) * up
        total_amp += amp
        amp *= 0.5
        block = max(1, block // 2)

    tex = tex / np.asarray(total_amp, dtype=dtype)
    if blur_iters and blur_iters > 0:
        tex = _box_blur2d(tex, iters=int(blur_iters))
    tex = _normalize01(tex, dtype)
    return tex


def _to_nchw(tex2d, channels, rng, dtype, colorize=True):
    """
    tex2d: (H,W) in [0,1]
    returns img: (C,H,W) in [0,1]
    """
    H, W = tex2d.shape
    if channels == 1:
        return tex2d[None, :, :].astype(dtype)

    img = np.zeros((3, H, W), dtype=dtype)

    if colorize:
        # random linear mix into RGB (keeps it “texture-ish”)
        a = rng.uniform(0.2, 1.0, size=(3,)).astype(dtype)
        b = rng.uniform(0.0, 0.4, size=(3,)).astype(dtype)
        for c in range(3):
            img[c] = np.clip(a[c] * tex2d + b[c], 0.0, 1.0)
    else:
        for c in range(3):
            img[c] = tex2d
    return img.astype(dtype)


def _pad_rows(rows, length, pad_token):
    """
    Put lists of tokens into one int64 array (N, length), filled up with pad_token.

    Returns the array and the lengths of the lists, shape (N,). One conversion at the end is much
    faster than one for every row.
    """
    padded = [row + [pad_token] * (length - len(row)) for row in rows]
    return np.asarray(padded, dtype=np.int64), np.asarray([len(row) for row in rows], dtype=np.int64)


def _make_lengths(rng, n_samples, min_len, max_len):
    if not 0 <= min_len <= max_len:
        raise ValueError(f"min_len must be in [0, max_len], got min_len={min_len}, max_len={max_len}")
    return rng.randint(int(min_len), int(max_len) + 1, size=(n_samples,), dtype=np.int64)


def _draw_tokens(rng, lengths, vocab_size):
    """
    Draw lengths[i] tokens from [3, vocab_size) for every row i, all in one call.

    RandomState gives the same numbers as with one call per row. Returns the tokens row after row
    and the row of each token, both of shape (sum of lengths,).
    """
    tokens = rng.randint(3, vocab_size, size=(int(lengths.sum()),), dtype=np.int64)
    return tokens, np.repeat(np.arange(len(lengths)), lengths)


def _frame_rows(tokens, lengths, T, pad_token, bos_token, eos_token):
    """Return the rows [BOS, lengths[i] tokens, EOS, PAD...] as an int64 array (N, T)."""
    out = np.full((len(lengths), T), pad_token, dtype=np.int64)
    position = np.arange(T)
    # A boolean mask is filled row after row, in the order of the tokens.
    out[(position >= 1) & (position <= lengths[:, None])] = tokens
    out[:, 0] = bos_token
    out[np.arange(len(lengths)), lengths + 1] = eos_token
    return out


def _shift_for_next_token(seqs, pad_token):
    """
    seqs: (N, T) int64
    returns:
      X = seqs[:, :-1]
      Y = seqs[:, 1:]
    """
    return seqs[:, :-1], seqs[:, 1:]


def _ensure_nchw_digits(digits, dtype):
    """
    Accepts digits as:
      (N, 28, 28) or (N, 1, 28, 28) or (N, C, H, W)
    Returns:
      digits: (N, 1, H, W) float in [0,1]
    """
    d = backend.to_device(digits, "cpu")
    if d.ndim == 3:
        d = d[:, None, :, :]
    elif d.ndim == 4:
        pass
    else:
        raise ValueError("digits must be (N,H,W) or (N,C,H,W)")

    # force 1 channel
    if d.shape[1] != 1:
        d = d[:, :1, :, :]

    d = d.astype(dtype)
    # normalize if looks like 0..255
    mx = float(np.max(d))
    if mx > 1.5:
        d = d / np.asarray(255.0, dtype=dtype)
    d = np.clip(d, 0.0, 1.0)
    return d


def _resolve_wall_bounce(x, y, vx, vy, r, W, H):
    # x,y,vx,vy are python floats; r float
    # left/right
    if x - r < 0:
        x = r
        vx = -vx
    elif x + r > (W - 1):
        x = (W - 1) - r
        vx = -vx
    # top/bottom
    if y - r < 0:
        y = r
        vy = -vy
    elif y + r > (H - 1):
        y = (H - 1) - r
        vy = -vy
    return x, y, vx, vy


def _check_frame_geometry(radius_range, frame_size, max_objects):
    """Check all allowed radii before the first random draw."""
    # For radii with sum s, opposite corners allow sqrt(2) * (side - s) >= s.
    # The worst pair has s = 2 * high.
    limit = (frame_size - 1) / (2 + math.sqrt(2) if max_objects >= 2 else 2)
    low, high = map(float, radius_range)
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high <= limit):
        raise ValueError(f"Invalid radius_range={radius_range} for frame_size={frame_size}. "
                         f"Use finite radii with 0 < min <= max <= {limit}.")


def _merge_fits(objects, i, j, radius, frame_size):
    """Check the proposed disk alone and against each surviving partner."""
    side = frame_size - 1
    if not 0 < radius <= side / 2:
        return False
    max_sum = 2 * side / (2 + math.sqrt(2))
    return all(radius + obj["r"] <= max_sum for k, obj in enumerate(objects) if k != i and k != j)


def _resolve_pair_collision(pi, pj, frame_size):
    """
    Elastic collision for equal masses in 2D.
    pi/pj are dicts with x,y,vx,vy,r.
    Returns collision_happened (bool).
    """
    dx = pj["x"] - pi["x"]
    dy = pj["y"] - pi["y"]
    rr = pi["r"] + pj["r"]
    dist2 = dx * dx + dy * dy
    if dist2 >= rr * rr:
        return False

    dist = math.sqrt(dist2)
    rvx = pi["vx"] - pj["vx"]
    rvy = pi["vy"] - pj["vy"]
    if dist == 0:
        # At coincident centers recover the incoming direction from the
        # relative velocity. With no relative motion choose the x axis.
        speed = math.hypot(rvx, rvy)
        nx, ny = (rvx / speed, rvy / speed) if speed else (1.0, 0.0)
    else:
        nx, ny = dx / dist, dy / dist

    vn = rvx * nx + rvy * ny

    # vn > 0: i moves towards j. Equal masses exchange the components of the velocity along the
    # normal. Objects that already move apart keep their velocities, or they would turn back.
    if vn > 0:
        pi["vx"] -= vn * nx
        pi["vy"] -= vn * ny
        pj["vx"] += vn * nx
        pj["vy"] += vn * ny

    # In a narrow frame only a diagonal contact may fit. Limit the larger
    # component and recover the other from dx**2 + dy**2 = rr**2.
    side = frame_size - 1
    span = side - rr
    if abs(nx) * rr > span or abs(ny) * rr > span:
        shorter = math.sqrt(rr * rr - span * span)
        sx, sy = (span, shorter) if abs(nx) > abs(ny) else (shorter, span)
        push_x = (math.copysign(sx, nx) - dx) / 2
        push_y = (math.copysign(sy, ny) - dy) / 2
    else:
        push = (rr - dist) * 0.5
        push_x, push_y = nx * push, ny * push

    # Translate the touching pair together if a wall blocks one object's
    # half of the push. Clamping each center independently loses separation.
    for axis, push in (("x", push_x), ("y", push_y)):
        a = pi[axis] - push
        b = pj[axis] + push
        lower = max(pi["r"] - a, pj["r"] - b)
        upper = min(side - pi["r"] - a, side - pj["r"] - b)
        shift = min(max(0.0, lower), upper)
        pi[axis] = a + shift
        pj[axis] = b + shift

    return True


def _square_mask(yy, xx, cy, cx, r):
    # axis-aligned square inscribed in a circle of radius r (so half-side ~ r / sqrt(2))
    half = r / math.sqrt(2.0)
    return (np.abs(yy - cy) <= half) & (np.abs(xx - cx) <= half)
