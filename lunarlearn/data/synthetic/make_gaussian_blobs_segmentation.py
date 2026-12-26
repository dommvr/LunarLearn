import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _to_active_device,
    _check_counts,
    _check_deviations,
)


def make_gaussian_blobs_segmentation(
    n_samples=200,
    image_size=128,
    n_blobs=6,
    sigma_range=(6.0, 20.0),   # in pixels
    channels=1,                # NCHW
    noise_std=0.02,
    return_image=True,
    shuffle=True,
    random_state=None,
    dtype=None,
):
    """
    Gaussian blobs segmentation:
      Each pixel belongs to the first blob minimizing d / sigma, where d is the
      Euclidean distance to its center and sigma is drawn from sigma_range in pixels.
      Image intensity uses the maximum exp(-0.5 * (d / sigma)**2), normalized by
      its peak over the image, with a background of 0.15 before adding noise.

    Output per sample:
      {"image": (C,H,W), "mask": (H,W)}  mask in [0..n_blobs-1], image in [0,1].
      With return_image=False only the mask is returned.

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, channels other than 1 or 3,
            n_blobs < 2, or a nonpositive or nonfinite endpoint in sigma_range.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(noise_std=noise_std)
    if not all(np.isfinite(s) and s > 0 for s in sigma_range):
        raise ValueError(f"sigma_range must contain positive finite widths, got {sigma_range}")
    H = W = int(image_size)
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    if n_blobs < 2:
        raise ValueError("n_blobs must be >= 2")

    rng = _get_rng(random_state)
    # Subpixel widths can round to zero even before squaring in float32.
    subpixel = min(sigma_range) < 1
    work_dtype = np.float64 if subpixel or max(sigma_range) > np.sqrt(np.finfo(dtype).max / 2) else dtype
    # Each coordinate varies on just one axis. Broadcast only when adding
    # the squared distances, avoiding two full (n_blobs, H, W) temporaries.
    yy = np.arange(H, dtype=work_dtype)[:, None]
    xx = np.arange(W, dtype=work_dtype)[None, :]

    samples = []

    for _ in range(n_samples):
        cy = rng.uniform(0.0, H - 1.0, size=(n_blobs,)).astype(work_dtype)
        cx = rng.uniform(0.0, W - 1.0, size=(n_blobs,)).astype(work_dtype)
        sig = rng.uniform(float(sigma_range[0]), float(sigma_range[1]), size=(n_blobs,)).astype(work_dtype)
        sig = sig[:, None, None]

        dy = yy - cy[:, None, None]  # (n_blobs, H, 1)
        dx = xx - cx[:, None, None]  # (n_blobs, 1, W)
        dist2 = dy * dy + dx * dx

        # Rank before exp: underflow would tie distant pixels. No additive
        # constant belongs in the variance, since it changes class boundaries.
        limits = np.finfo(work_dtype)
        logarithmic = sig.min() < H * np.sqrt(limits.tiny) or sig.max() > np.sqrt(limits.max / 2)
        if logarithmic:
            # Even float64 can overflow d**2 / sigma**2. Compare its logarithm
            # instead. At a center log(0) = -inf is the correct minimum.
            with np.errstate(divide="ignore"):
                cost = np.log(dist2) - 2 * np.log(sig) - np.log(2.0)
        else:
            denom = 2.0 * sig**2
            cost = dist2 / denom
        mask = np.argmin(cost, axis=0).astype(np.int64)
        out = {"mask": mask}

        if return_image:
            # max(exp(-cost)) = exp(-min(cost)). Exponentiate only the
            # winning plane (H,W), and skip rendering for masks alone.
            if not logarithmic and not subpixel and np.dtype(work_dtype) == np.float64:
                # Retain the original rounding of ordinary images only.
                cost = dist2 / (denom + 1e-12)
            best = cost.min(axis=0)
            if logarithmic:
                with np.errstate(over="ignore"):
                    raw = np.exp(best)
                # If even the minimum overflows, only the global minima
                # have nonzero relative brightness.
                best = np.where(best == best.min(), 0.0, np.inf) if np.isinf(raw.min()) else raw
            if subpixel:
                # Divide by the peak in log space, so at least one score is 1.
                best -= best.min()
            img = np.zeros((channels, H, W), dtype=dtype)
            smax = np.exp(-best)
            if not subpixel:
                smax = smax / (np.max(smax) + np.asarray(1e-12, dtype=dtype))

            if channels == 1:
                img[0] = np.clip(0.15 + 0.85 * smax, 0.0, 1.0)
            else:
                cols = rng.uniform(0.2, 1.0, size=(n_blobs, 3)).astype(dtype)
                for c in range(3):
                    img[c] = np.clip(0.15 + 0.85 * smax * cols[:, c][mask], 0.0, 1.0)

            if noise_std and noise_std > 0:
                img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(dtype)

            out["image"] = np.clip(img, 0.0, 1.0).astype(dtype)

        samples.append(out)

    if shuffle:
        perm = _get_rng(random_state).permutation(len(samples))
        samples = [samples[i] for i in perm.tolist()]

    return _to_active_device(samples)
