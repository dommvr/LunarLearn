import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _make_grid,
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
      pick n_blobs centers, compute Gaussian score maps, assign each pixel to argmax blob.

    Output per sample:
      {"image": (C,H,W), "mask": (H,W)}  mask in [0..n_blobs-1]

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device: floats in `dtype` (backend.DTYPE by default), integers in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: For a wrong number of samples, a negative deviation, channels other than 1 or 3,
            or n_blobs < 2.
    """
    if dtype is None:
        dtype = backend.DTYPE
    _check_counts(n_samples=n_samples)
    _check_deviations(noise_std=noise_std)
    _check_deviations(sigma_range=min(sigma_range))
    H = W = int(image_size)
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    if n_blobs < 2:
        raise ValueError("n_blobs must be >= 2")

    rng = _get_rng(random_state)
    yy, xx = _make_grid(H, W, dtype=dtype)

    samples = []

    for _ in range(n_samples):
        cy = rng.uniform(0.0, H - 1.0, size=(n_blobs,)).astype(dtype)
        cx = rng.uniform(0.0, W - 1.0, size=(n_blobs,)).astype(dtype)
        sig = rng.uniform(float(sigma_range[0]), float(sigma_range[1]), size=(n_blobs,)).astype(dtype)

        dy = yy[None, :, :] - cy[:, None, None]
        dx = xx[None, :, :] - cx[:, None, None]
        dist2 = dy * dy + dx * dx

        # scores: exp(-dist2/(2*sigma^2))
        denom = 2.0 * (sig[:, None, None] ** 2) + np.asarray(1e-12, dtype=dtype)
        scores = np.exp(-dist2 / denom)

        # exp() decreases, so the largest score has the smallest exponent. Far from narrow blobs all
        # scores underflow to 0, and only the exponents still tell which blob is the nearest.
        mask = np.argmin(dist2 / denom, axis=0).astype(np.int64)

        out = {"mask": mask}

        if return_image:
            img = np.zeros((channels, H, W), dtype=dtype)
            # Render using normalized max score to create smooth-ish intensity
            smax = np.max(scores, axis=0)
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
