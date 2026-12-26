import lunarlearn.core.backend.backend as backend
from lunarlearn.data.augmentation.utils import (_as_float_img,
                                                pad_chw,
                                                resize_chw,
                                                affine_chw,
                                                _matrix_around_center,
                                                _homography_from_4pts,
                                                perspective_chw,
                                                center_crop_chw,
                                                _check_sampling,
                                                _clamp01,
                                                _conv1d_h,
                                                _conv1d_v,
                                                _gaussian_kernel1d,
                                                _grid_sample_chw,
                                                _like_input,
                                                _mixup,
                                                _permutation,
                                                _prepare_mix,
                                                _rand,
                                                _randint,
                                                _uniform)
import math
import numpy as np


# All transforms of this file take one image (C, H, W), a NumPy or CuPy array, and follow
# the same rules:
# - uint8 is divided by 255. Floating-point images are expected in [0, 1]. Other dtypes
#   raise ValueError.
# - The result has the backend dtype and stays on the device of the input, also when the
#   transform was not drawn (probability p), so all images of a batch match.
# - The input is never changed. The result may be a view of it.
# - Random numbers come from np.random on the host: one seed, one result on CPU and GPU.


def _check_scale(scale):
    """Return the range of a scale as floats. Coordinates are divided by it."""
    low, high = float(scale[0]), float(scale[1])
    if min(low, high) <= 0:
        raise ValueError(f"scale must contain only values above 0, got {scale}")
    return low, high


# --------------------------------------------
# Geometric augmentations
# --------------------------------------------

class RandomCropPadResize:
    """
    Add a black border and cut out a random window of a fixed size.

    With (H, W) of the padded image, the window starts at a random row 0..H - out_h and
    column 0..W - out_w. If the window does not fit, the padded image is first enlarged, with
    its proportions kept, until it does. The result therefore always has the size out_size.

    Parameters
    ----------
    out_size : int or tuple of int
        Size (out_h, out_w) of the result, or one number for a square.
    pad : int, default 4
        Width of the border on every side, in pixels.
    p : float, default 1.0
        Probability of the crop. Otherwise the whole image is resized to out_size.
    mode : str, default "bilinear"
        Interpolation of the resizing, "bilinear" or "nearest".
    """
    def __init__(self, out_size, pad=4, p=1.0, mode="bilinear"):
        self.out_h, self.out_w = (out_size, out_size) if isinstance(out_size, int) else out_size
        self.pad = int(pad)
        self.p = float(p)
        self.mode, _ = _check_sampling(mode)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() >= self.p:
            return resize_chw(img, self.out_h, self.out_w, mode=self.mode)

        x = pad_chw(img, self.pad, value=0.0)
        C, H, W = x.shape
        ch, cw = self.out_h, self.out_w
        if H < ch or W < cw:
            scale = max(ch / H, cw / W)
            H, W = max(ch, round(H * scale)), max(cw, round(W * scale))
            x = resize_chw(x, H, W, mode=self.mode)
        if H == ch and W == cw:
            return x
        y0 = _randint(0, H - ch + 1)
        x0 = _randint(0, W - cw + 1)
        return x[:, y0:y0+ch, x0:x0+cw]


class RandomHorizontalFlip:
    """
    Turn the image left to right, i.e. reverse the axis W.

    Parameters
    ----------
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, p=0.5):
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() < self.p:
            return img[:, :, ::-1]
        return img


class RandomVerticalFlip:
    """
    Turn the image upside down, i.e. reverse the axis H.

    Parameters
    ----------
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, p=0.5):
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() < self.p:
            return img[:, ::-1, :]
        return img


class RandomRotation:
    """
    Rotate the image around its center by a random angle.

    Parameters
    ----------
    degrees : float, default 10.0
        The angle is uniform in [-degrees, degrees].
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.
    """
    def __init__(self, degrees=10.0, mode="bilinear", padding="zeros"):
        self.deg = float(degrees)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        C, H, W = img.shape
        a = _uniform(-self.deg, self.deg) * math.pi / 180.0
        ca, sa = math.cos(a), math.sin(a)

        # output -> input mapping
        M = _matrix_around_center(ca, sa, -sa, ca, H, W)
        return affine_chw(img, M, mode=self.mode, padding=self.padding)


class RandomTranslate:
    """
    Move the image by a random distance, separately in x and y.

    Parameters
    ----------
    max_shift : float, default 4
        Both shifts are uniform in [-max_shift, max_shift] pixels. They do not have to be whole.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.
    """
    def __init__(self, max_shift=4, mode="bilinear", padding="zeros"):
        self.max_shift = float(max_shift)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        dx = _uniform(-self.max_shift, self.max_shift)
        dy = _uniform(-self.max_shift, self.max_shift)
        M = [[1.0, 0.0, dx],
             [0.0, 1.0, dy]]
        return affine_chw(img, M, mode=self.mode, padding=self.padding)


class RandomShear:
    """
    Shear the image around its center, in x and in y at the same time.

    An output pixel at the distance (x, y) from the center is read from
    (x + tan(a) y, y + tan(b) x), with two separate random angles a and b.

    Parameters
    ----------
    shear_deg : float, default 10.0
        Both angles are uniform in [-shear_deg, shear_deg] degrees.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.
    """
    def __init__(self, shear_deg=10.0, mode="bilinear", padding="zeros"):
        self.shear = float(shear_deg) * math.pi / 180.0
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        shx = _uniform(-self.shear, self.shear)
        shy = _uniform(-self.shear, self.shear)

        C, H, W = img.shape
        M = _matrix_around_center(1.0, math.tan(shx), math.tan(shy), 1.0, H, W)
        return affine_chw(img, M, mode=self.mode, padding=self.padding)


class RandomAffine:
    """
    Rotate, scale, shear and move the image at once, with one interpolation.

    An output pixel at the offset d from the center is read from the offset
    R(angle) S(shear) d / scale + shift, where R is a rotation and S = [[1, tan(shear)], [0, 1]].

    Parameters
    ----------
    degrees : float, default 10.0
        The angle is uniform in [-degrees, degrees].
    translate : float, default 0.1
        The shifts are uniform in [-translate * W, translate * W] and the same for H.
    scale : tuple of float, default (0.9, 1.1)
        Range of the scale. Above 1 objects become larger, below 1 smaller.
    shear_deg : float, default 10.0
        The angle of the shear in x is uniform in [-shear_deg, shear_deg] degrees.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.

    Raises
    ------
    ValueError
        If scale contains a value of 0 or less.
    """
    def __init__(self, degrees=10.0, translate=0.1, scale=(0.9, 1.1), shear_deg=10.0,
                 mode="bilinear", padding="zeros"):
        self.deg = float(degrees)
        self.translate = float(translate)
        self.scale = _check_scale(scale)
        self.shear = float(shear_deg)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        C, H, W = img.shape
        a = _uniform(-self.deg, self.deg) * math.pi / 180.0
        ca, sa = math.cos(a), math.sin(a)

        sc = _uniform(self.scale[0], self.scale[1])

        sh = _uniform(-self.shear, self.shear) * math.pi / 180.0
        tsh = math.tan(sh)

        max_dx = self.translate * W
        max_dy = self.translate * H
        dx = _uniform(-max_dx, max_dx)
        dy = _uniform(-max_dy, max_dy)

        # A = R @ S / sc with the rotation R = [[ca, sa], [-sa, ca]] and the shear in x
        # S = [[1, tsh], [0, 1]]. The matrix maps output -> input, so a scale of 2 must read
        # points at half the distance from the center: hence the division.
        M = _matrix_around_center(
            ca / sc, (ca*tsh + sa) / sc,
            -sa / sc, (ca - sa*tsh) / sc,
            H, W, dx, dy,
        )

        return affine_chw(img, M, mode=self.mode, padding=self.padding)


class RandomZoom:
    """
    Enlarge or shrink the image around its center, without changing its size (H, W).

    Parameters
    ----------
    scale : tuple of float, default (0.8, 1.2)
        Range of the scale. Above 1 objects become larger and the edges are cut off, below 1
        they become smaller and the edges are filled according to padding.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.

    Raises
    ------
    ValueError
        If scale contains a value of 0 or less.
    """
    def __init__(self, scale=(0.8, 1.2), mode="bilinear", padding="zeros"):
        self.scale = _check_scale(scale)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        C, H, W = img.shape
        sc = _uniform(self.scale[0], self.scale[1])
        # output -> input: a scale of 2 reads points at half the distance from the center
        M = _matrix_around_center(1.0 / sc, 0.0, 0.0, 1.0 / sc, H, W)
        return affine_chw(img, M, mode=self.mode, padding=self.padding)


class RandomPerspective:
    """
    Change the perspective, as if the image was seen from another side.

    The corners of the output are read from the corners of the input moved by random
    distances. The homography through these four pairs of points gives all other pixels.

    Parameters
    ----------
    distortion : float, default 0.2
        Each corner moves by up to distortion * W in x and distortion * H in y.
    p : float, default 0.5
        Probability of the change.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "zeros"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.
    """
    def __init__(self, distortion=0.2, p=0.5, mode="bilinear", padding="zeros"):
        self.d = float(distortion)
        self.p = float(p)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() >= self.p:
            return img
        C, H, W = img.shape

        def jitter(x, y):
            return (x + _uniform(-self.d, self.d) * W,
                    y + _uniform(-self.d, self.d) * H)

        # destination corners (output). With one row or column some corners would be equal
        # and give no unique homography, so they are always at least one pixel apart.
        w, h = max(W-1, 1), max(H-1, 1)
        dst = [(0,0), (w,0), (w,h), (0,h)]
        # source corners (input) jittered
        src = [jitter(x, y) for x, y in dst]

        # compute homography Hm that maps output->input: dst -> src
        Hm = _homography_from_4pts(dst, src)
        return perspective_chw(img, Hm, mode=self.mode, padding=self.padding)


class CenterCrop:
    """
    Cut out the middle of the image.

    Parameters
    ----------
    size : int or tuple of int
        Size (h, w) of a crop, or one number for a square.

    Raises
    ------
    ValueError
        If a crop is larger than the image.
    """
    def __init__(self, size):
        self.h, self.w = (size, size) if isinstance(size, int) else size

    def __call__(self, img):
        return center_crop_chw(_as_float_img(img), self.h, self.w)


class FiveCrop:
    """
    Return a list of five crops: top left, top right, bottom left, bottom right, center.

    It is meant for evaluation, where the predictions of the crops are averaged. The result
    is a list, so a collate function must keep lists.

    Parameters
    ----------
    size : int or tuple of int
        Size (h, w) of a crop, or one number for a square.

    Raises
    ------
    ValueError
        If a crop is larger than the image.
    """
    def __init__(self, size):
        self.h, self.w = (size, size) if isinstance(size, int) else size

    def __call__(self, img):
        img = _as_float_img(img)
        C, H, W = img.shape
        ch, cw = self.h, self.w
        cc = center_crop_chw(img, ch, cw)  # checks that the crop fits
        tl = img[:, 0:ch, 0:cw]
        tr = img[:, 0:ch, W-cw:W]
        bl = img[:, H-ch:H, 0:cw]
        br = img[:, H-ch:H, W-cw:W]
        return [tl, tr, bl, br, cc]


class TenCrop:
    """
    Return the five crops of FiveCrop, followed by the horizontal flip of each one.

    Parameters
    ----------
    size : int or tuple of int
        Size (h, w) of a crop, or one number for a square.

    Raises
    ------
    ValueError
        If a crop is larger than the image.
    """
    def __init__(self, size):
        self.five = FiveCrop(size)

    def __call__(self, img):
        crops = self.five(img)
        flips = [c[:, :, ::-1] for c in crops]
        return crops + flips

# --------------------------------------------
# Photometric augmentations (assume [0,1])
# --------------------------------------------

class ColorJitter:
    """
    Change brightness, contrast, saturation and hue by random amounts.

    The steps run in this order, and the result is clipped to [0, 1] once at the end:
        brightness:  x + b
        contrast:    mean + c (x - mean), with the mean of each channel
        saturation:  gray + s (x - gray), with gray = 0.2989 R + 0.587 G + 0.114 B
        hue:         rotation of the color plane (U, V) of YUV by the angle h pi

    Saturation and hue need three channels and are skipped for other images. Normalize must
    come after this transform, because of the clipping.

    Parameters
    ----------
    brightness : float, default 0.0
        b is uniform in [-brightness, brightness].
    contrast : float, default 0.0
        c is uniform in [max(0, 1 - contrast), 1 + contrast]. 0 gives the mean of the channel,
        and a factor below 0 would invert the image.
    saturation : float, default 0.0
        s is uniform in [max(0, 1 - saturation), 1 + saturation]. 0 gives a gray image.
    hue : float, default 0.0
        h is uniform in [-hue, hue]. 1 is half a turn.
    p : float, default 1.0
        Probability of the change.
    """
    def __init__(self, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0, p=1.0):
        self.b = float(brightness)
        self.c = float(contrast)
        self.s = float(saturation)
        self.h = float(hue)
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img

        x = img

        # brightness
        if self.b > 0:
            delta = _uniform(-self.b, self.b)
            x = x + delta

        # contrast
        if self.c > 0:
            factor = _uniform(max(0.0, 1 - self.c), 1 + self.c)
            mean = xp.mean(x, axis=(1,2), keepdims=True)
            x = (x - mean) * factor + mean

        # saturation and hue only for RGB
        if x.shape[0] == 3:
            # grayscale for saturation
            if self.s > 0:
                sf = _uniform(max(0.0, 1 - self.s), 1 + self.s)
                gray = (0.2989*x[0] + 0.5870*x[1] + 0.1140*x[2])[None, :, :]
                x = gray + sf * (x - gray)

            # hue rotate in UV space (approx)
            if self.h > 0:
                ang = _uniform(-self.h, self.h) * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                # YUV-ish
                Y = 0.299*x[0] + 0.587*x[1] + 0.114*x[2]
                U = -0.14713*x[0] - 0.28886*x[1] + 0.436*x[2]
                V = 0.615*x[0] - 0.51499*x[1] - 0.10001*x[2]
                U2 = ca*U - sa*V
                V2 = sa*U + ca*V
                R = Y + 1.13983*V2
                G = Y - 0.39465*U2 - 0.58060*V2
                B = Y + 2.03211*U2
                x = xp.stack([R, G, B], axis=0)

        return _clamp01(x)


class GammaCorrection:
    """
    Raise the values to a random power: x ** gamma, after clipping x to [0, 1].

    Parameters
    ----------
    gamma : tuple of float, default (0.8, 1.2)
        Range of the power. Above 1 the image becomes darker, below 1 brighter.
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, gamma=(0.8, 1.2), p=0.5):
        self.g0, self.g1 = float(gamma[0]), float(gamma[1])
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        g = _uniform(self.g0, self.g1)
        return _clamp01(xp.power(_clamp01(img), g))


class RandomGrayscale:
    """
    Replace all three channels by 0.2989 R + 0.587 G + 0.114 B.

    Images with another number of channels are only converted.

    Parameters
    ----------
    p : float, default 0.2
        Probability of the change.
    """
    def __init__(self, p=0.2):
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if img.shape[0] != 3 or _rand() >= self.p:
            return img
        gray = (0.2989*img[0] + 0.5870*img[1] + 0.1140*img[2])[None, :, :]
        return xp.repeat(gray, 3, axis=0)


class Invert:
    """
    Invert the image: 1 - x. Expects values in [0, 1], so use it before Normalize.

    Parameters
    ----------
    p : float, default 0.2
        Probability of the change.
    """
    def __init__(self, p=0.2):
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() < self.p:
            return 1.0 - img
        return img


class Solarize:
    """
    Invert the bright pixels: 1 - x where x >= threshold. Expects values in [0, 1].

    Parameters
    ----------
    threshold : float, default 0.5
        Smallest value that is inverted.
    p : float, default 0.2
        Probability of the change.
    """
    def __init__(self, threshold=0.5, p=0.2):
        self.t = float(threshold)
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        return xp.where(img >= self.t, 1.0 - img, img)


class Posterize:
    """
    Round the values to 2 ** bits equally spaced levels in [0, 1].

    Parameters
    ----------
    bits : int, default 4
        Number of bits per channel, at least 1.
    p : float, default 0.2
        Probability of the change.

    Raises
    ------
    ValueError
        If bits < 1, which leaves no levels between 0 and 1.
    """
    def __init__(self, bits=4, p=0.2):
        self.bits = int(bits)
        if self.bits < 1:
            raise ValueError(f"bits must be at least 1, got {bits}")
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        levels = float(2 ** self.bits - 1)
        return xp.round(img * levels) / levels


class HistogramEqualize:
    """
    Spread the values so that all brightness levels are used about equally often.

    Each channel is handled separately: [0, 1] is divided into equal bins, and a pixel becomes
    the share of pixels in its own bin and all lower ones. This is the global method, not CLAHE.

    Parameters
    ----------
    bins : int, default 256
        Number of bins.
    p : float, default 0.2
        Probability of the change.

    Raises
    ------
    ValueError
        If the image contains NaN, which belongs to no bin.
    """
    def __init__(self, bins=256, p=0.2):
        self.bins = int(bins)
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img

        if xp.isnan(img).any():
            raise ValueError(
                "HistogramEqualize got an image with NaN, which belongs to no bin. "
                "Replace the missing pixels first, e.g. with nan_to_num."
            )

        C, H, W = img.shape
        out = xp.empty_like(img)
        # One channel at a time. A single pass over all channels is faster on the GPU, but up to
        # twice as slow on the CPU, where images from a dataset are.
        for c in range(C):
            x = _clamp01(img[c]).ravel()
            # Bin b holds [b / bins, (b + 1) / bins), and the last one also the value 1. The
            # same index counts the pixels and reads the result, so both always agree.
            idx = xp.minimum((x * self.bins).astype(xp.int64), self.bins - 1)
            hist = xp.bincount(idx, minlength=self.bins)
            cdf = xp.cumsum(hist).astype(img.dtype) / (H * W)
            out[c] = cdf[idx].reshape(H, W)
        return out


# --------------------------------------------
# Noise / blur / compression-ish
# --------------------------------------------

class GaussianNoise:
    """
    Add normal noise with the mean 0 to every value and clip the result to [0, 1].

    Parameters
    ----------
    std : float, default 0.05
        Standard deviation of the noise.
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, std=0.05, p=0.5):
        self.std = float(std)
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        noise = xp.asarray(np.random.normal(0.0, self.std, size=img.shape), dtype=img.dtype)
        return _clamp01(img + noise)


class SaltPepperNoise:
    """
    Make random pixels white (1) or black (0) in all channels.

    Parameters
    ----------
    amount : float, default 0.02
        Probability that a pixel is replaced.
    salt_vs_pepper : float, default 0.5
        Probability that a replaced pixel is white.
    p : float, default 0.5
        Probability of the change.
    """
    def __init__(self, amount=0.02, salt_vs_pepper=0.5, p=0.5):
        self.amount = float(amount)
        self.svp = float(salt_vs_pepper)
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        mask = np.random.rand(*img.shape[1:]) < self.amount
        salt = np.random.rand(*img.shape[1:]) < self.svp
        # (H, W) masks select the same pixels in every channel
        return xp.where(xp.asarray(mask), xp.asarray(salt, dtype=img.dtype), img)


class GaussianBlur:
    """
    Blur the image with a Gaussian kernel exp(-(x^2 + y^2) / (2 sigma^2)).

    The kernel is a product of a row and a column, so two 1D convolutions replace one in 2D.
    It has the radius max(1, int(3 sigma)). Borders are reflected.

    Parameters
    ----------
    sigma : tuple of float, default (0.5, 1.5)
        Range of the standard deviation, in pixels.
    p : float, default 0.3
        Probability of the change.

    Raises
    ------
    ValueError
        If sigma contains a value of 0 or less.
    """
    def __init__(self, sigma=(0.5, 1.5), p=0.3):
        self.s0, self.s1 = float(sigma[0]), float(sigma[1])
        if min(self.s0, self.s1) <= 0:
            raise ValueError(f"sigma must contain only values above 0, got {sigma}")
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() >= self.p:
            return img
        s = _uniform(self.s0, self.s1)
        radius = max(1, int(3 * s))
        k = _gaussian_kernel1d(s, radius)
        x = _conv1d_h(img, k)
        x = _conv1d_v(x, k)
        return _clamp01(x)


class MotionBlur:
    """
    Replace each pixel by the mean of ksize pixels in its row or in its column.

    The direction is random, each with the probability 1/2. Borders are reflected.

    Parameters
    ----------
    ksize : int, default 7
        Number of averaged pixels. It is odd, so the window has its pixel in the middle.
    p : float, default 0.2
        Probability of the change.

    Raises
    ------
    ValueError
        If ksize is even or less than 1.
    """
    def __init__(self, ksize=7, p=0.2):
        self.ksize = int(ksize)
        if self.ksize < 1 or self.ksize % 2 == 0:
            raise ValueError(f"ksize must be an odd number of at least 1, got {ksize}")
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        if _rand() >= self.p:
            return img
        ker = np.full(self.ksize, 1.0 / self.ksize)
        # random direction: horizontal or vertical (cheap)
        conv = _conv1d_h if _randint(0, 2) == 0 else _conv1d_v
        return _clamp01(conv(img, ker))


class FakeJPEGArtifacts:
    """
    Imitate strong JPEG compression: visible blocks with few levels of detail.

    It is not real JPEG. In each block of each channel the mean m stays, and the differences
    from it are rounded to the step 1 / q: m + round((x - m) q) / q. Small differences vanish,
    so blocks become flat, and since each block has its own m, their borders become visible.

    Parameters
    ----------
    block : int, default 8
        Side of a block in pixels. Blocks at the right and bottom edge may be smaller.
    q : tuple of int, default (8, 32)
        Range of the quality q, both ends included. A smaller q gives stronger artifacts.
    p : float, default 0.2
        Probability of the change.

    Raises
    ------
    ValueError
        If block or a value of q is less than 1.
    """
    def __init__(self, block=8, q=(8, 32), p=0.2):
        self.block = int(block)
        self.q0, self.q1 = int(q[0]), int(q[1])
        if self.block < 1:
            raise ValueError(f"block must be at least 1, got {block}")
        if min(self.q0, self.q1) < 1:
            raise ValueError(f"q must contain only values of at least 1, got {q}")
        self.p = float(p)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        C, H, W = img.shape
        q = _randint(self.q0, self.q1 + 1)
        bh, bw = min(self.block, H), min(self.block, W)
        rows, cols = math.ceil(H / bh), math.ceil(W / bw)

        # Sum each block at once: fill the last blocks with zeros and split both axes,
        # (C, H, W) -> (C, rows, bh, cols, bw) -> (C, rows, cols).
        full = pad_chw(img, (0, rows*bh - H, 0, cols*bw - W))
        total = full.reshape(C, rows, bh, cols, bw).sum(axis=(2, 4))
        # The added zeros do not count, so divide by the number of real pixels.
        heights = np.minimum(bh, H - bh*np.arange(rows))
        widths = np.minimum(bw, W - bw*np.arange(cols))
        mean = total / xp.asarray(np.outer(heights, widths), dtype=img.dtype)
        mean = xp.repeat(xp.repeat(mean, bh, axis=1), bw, axis=2)[:, :H, :W]

        # quantize coarsely around the mean of the block
        return _clamp01(mean + xp.round((img - mean) * q) / q)


# --------------------------------------------
# Occlusion / mixing
# --------------------------------------------

class RandomErasing:
    """
    Replace a random rectangle of the image, in all channels.

    The network then cannot rely on a single part of an object. A rectangle that does not fit
    in the image is drawn again, up to 10 times in total. If none fits, the sides of the last
    one are cut to the image, so the change always happens with the probability p.

    Parameters
    ----------
    p : float, default 0.25
        Probability of the change.
    area : tuple of float, default (0.02, 0.2)
        Range of the share of the image that the rectangle covers.
    aspect : tuple of float, default (0.3, 3.3)
        Range of height / width of the rectangle. The logarithm is uniform, so the ratios r and
        1 / r are equally likely.
    value : float or "random", default "random"
        New value of the pixels, or "random" for uniform noise from [0, 1).

    Raises
    ------
    ValueError
        If aspect contains a value of 0 or less.
    """
    def __init__(self, p=0.25, area=(0.02, 0.2), aspect=(0.3, 3.3), value="random"):
        self.p = float(p)
        self.a0, self.a1 = float(area[0]), float(area[1])
        self.r0, self.r1 = float(aspect[0]), float(aspect[1])
        if min(self.r0, self.r1) <= 0:
            raise ValueError(f"aspect must contain only values above 0, got {aspect}")
        self.value = value

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        C, H, W = img.shape
        A = H * W
        for _ in range(10):
            target = _uniform(self.a0, self.a1) * A
            ar = math.exp(_uniform(math.log(self.r0), math.log(self.r1)))
            # h * w = target and h / w = ar
            h = int(round(math.sqrt(target * ar)))
            w = int(round(math.sqrt(target / ar)))
            if h <= H and w <= W:
                break
        h = max(1, min(h, H))
        w = max(1, min(w, W))
        y0 = _randint(0, H - h + 1)
        x0 = _randint(0, W - w + 1)
        out = img.copy()
        if self.value == "random":
            out[:, y0:y0+h, x0:x0+w] = xp.asarray(np.random.rand(C, h, w), dtype=img.dtype)
        else:
            out[:, y0:y0+h, x0:x0+w] = float(self.value)
        return out


class Cutout(RandomErasing):
    """
    Another name of RandomErasing, with the same arguments and defaults.

    The original Cutout erases a square with zeros: Cutout(aspect=(1, 1), value=0).
    """


class GridMask:
    """
    Set regular horizontal and vertical stripes of the image to 0.

    The stripes repeat every d pixels over the whole image, starting from a random offset, so
    a stripe can be cut by any edge. A pixel stays only if neither its row nor its column is
    removed: on average this is the share (1 - ratio)^2 of the image.

    Parameters
    ----------
    p : float, default 0.2
        Probability of the change.
    d : tuple of int, default (16, 32)
        Range of the period in pixels, both ends included. On a smaller image the period is
        the shorter side, because a wider stripe could remove the whole image.
    ratio : float, default 0.5
        Width of a stripe as a share of d, i.e. the share of removed rows and of removed
        columns, not of removed pixels. The width is rounded down to whole pixels. On an image
        with one row or column it is therefore 0, and nothing is removed.
    """
    def __init__(self, p=0.2, d=(16, 32), ratio=0.5):
        self.p = float(p)
        self.d0, self.d1 = int(d[0]), int(d[1])
        self.ratio = float(ratio)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        C, H, W = img.shape
        d = min(_randint(self.d0, self.d1 + 1), H, W)
        l = int(d * self.ratio)
        y0 = _randint(0, d)
        x0 = _randint(0, d)
        # The remainder makes the grid periodic in both directions from the offset, so the
        # stripes cut by the top and left edges are there too.
        keep_y = (np.arange(H) - y0) % d >= l
        keep_x = (np.arange(W) - x0) % d >= l
        mask = xp.asarray(np.outer(keep_y, keep_x), dtype=img.dtype)  # (H, W)
        return img * mask[None, :, :]


# MixUp / CutMix are batch-level transforms (they need two samples)
# They should be applied AFTER collation, in training step or a batch-transform hook.

def mixup_batch(X, Y, alpha=0.2, num_classes=None):
    """
    Blend each sample of a batch with another one, and their labels in the same proportion.

    With one lambda ~ Beta(alpha, alpha) and one random permutation of the batch:
        X' = lambda X + (1 - lambda) X[perm]
        Y' = lambda Y + (1 - lambda) Y[perm]
    CrossEntropy takes only class numbers. Train with KLDivergence()(softmax(logits), Y'), which
    has the same gradient as the cross-entropy with the soft labels Y'.

    Args:
        X (array or Tensor): Batch (N, ...). uint8 is divided by 255.
        Y (array or Tensor): One-hot or soft labels (N, K), or class numbers (N,) together
            with num_classes. It is on the same device as X.
        alpha (float): Strength of the mix. Small values give lambda close to 0 or 1, the
            value 1 a uniform lambda, and 0 returns the batch unmixed.
        num_classes (int, optional): Number of classes K. Required for integer labels.

    Returns:
        tuple: (X', Y') in the backend dtype, on the device of the inputs, with labels
        (N, K). A Tensor gives a Tensor, without a gradient.

    Raises:
        ValueError: If alpha < 0, if X has an integer dtype other than uint8, if integer labels
            come without num_classes, or if a class number is out of range.
    """
    return _mixup(X, Y, alpha, num_classes, _as_float_img)


def cutmix_batch(X, Y, alpha=1.0, num_classes=None):
    """
    Paste a rectangle of another image into each image, and mix the labels by the area.

    With l ~ Beta(alpha, alpha), the rectangle has the sides H sqrt(1 - l) and W sqrt(1 - l)
    and a random center. It is the same for the whole batch, and an edge of the image may cut
    it. The labels therefore use the share of pixels that really stay:
        lambda = 1 - pasted pixels / (H W)
        Y' = lambda Y + (1 - lambda) Y[perm]
    CrossEntropy takes only class numbers. Train with KLDivergence()(softmax(logits), Y'), which
    has the same gradient as the cross-entropy with the soft labels Y'.

    Args:
        X (array or Tensor): Batch of images (N, C, H, W). uint8 is divided by 255.
        Y (array or Tensor): One-hot or soft labels (N, K), or class numbers (N,) together
            with num_classes. It is on the same device as X.
        alpha (float): Parameter of the Beta distribution. 1 gives a uniform l, and 0 returns
            the batch unmixed.
        num_classes (int, optional): Number of classes K. Required for integer labels.

    Returns:
        tuple: (X', Y') in the backend dtype, on the device of the inputs, with labels
        (N, K). A Tensor gives a Tensor, without a gradient.

    Raises:
        ValueError: If alpha < 0, if X has an integer dtype other than uint8, if integer labels
            come without num_classes, or if a class number is out of range.
    """
    Xd, Yd = _prepare_mix(X, Y, alpha, num_classes, _as_float_img)
    if alpha > 0:
        xp = backend.get_array_module(Xd)
        N, C, H, W = Xd.shape
        lam = float(np.random.beta(alpha, alpha))
        perm = xp.asarray(_permutation(N), dtype=xp.int64)

        # bbox area = (1-lam)
        cut_ratio = math.sqrt(1.0 - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        cx = _randint(0, W)
        cy = _randint(0, H)

        x1 = max(0, cx - cut_w // 2)
        x2 = min(W, cx + cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(H, cy + cut_h // 2)

        source = Xd
        Xd = source.copy()
        Xd[:, :, y1:y2, x1:x2] = source[perm, :, y1:y2, x1:x2]

        lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / float(W * H))
        Yd = lam_adj * Yd + (1.0 - lam_adj) * Yd[perm]
    return _like_input(Xd, X), _like_input(Yd, Y)


# --------------------------------------------
# Deformation
# --------------------------------------------

class ElasticTransform:
    """
    Bend the image with smooth random shifts, as in handwriting.

    Each pixel gets a random shift in x and in y from a normal distribution. The two fields
    are blurred with a Gaussian of width sigma, so that neighbours move together, and then
    multiplied by alpha. The blur also makes them smaller: far from the edges the shifts have
    the standard deviation alpha * sum(k^2), with the weights k of the 1D kernel.

    Parameters
    ----------
    alpha : float, default 8.0
        Strength of the shifts.
    sigma : float, default 3.0
        Smoothness of the shifts, in pixels. Must be above 0.
    p : float, default 0.2
        Probability of the change.
    mode : str, default "bilinear"
        Interpolation, "bilinear" or "nearest".
    padding : str, default "border"
        Pixels read from outside the image: "zeros", or "border" for the closest edge pixel.

    Raises
    ------
    ValueError
        If sigma <= 0.
    """
    def __init__(self, alpha=8.0, sigma=3.0, p=0.2, mode="bilinear", padding="border"):
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        if self.sigma <= 0:
            raise ValueError(f"sigma must be above 0, got {sigma}")
        self.p = float(p)
        self.mode, self.padding = _check_sampling(mode, padding)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        if _rand() >= self.p:
            return img
        C, H, W = img.shape

        # random displacement fields in x and y, blurred together as two channels: (2, H, W)
        shift = xp.asarray(np.random.normal(0.0, 1.0, size=(2, H, W)), dtype=img.dtype)

        # smooth via gaussian blur (reuse our kernels)
        radius = max(1, int(3 * self.sigma))
        k = _gaussian_kernel1d(self.sigma, radius)
        dx, dy = _conv1d_v(_conv1d_h(shift, k), k) * self.alpha

        ys = xp.arange(H, dtype=img.dtype)
        xs = xp.arange(W, dtype=img.dtype)
        yy, xx = xp.meshgrid(ys, xs, indexing="ij")

        grid_y = yy + dy
        grid_x = xx + dx
        return _grid_sample_chw(img, grid_y, grid_x, mode=self.mode, padding=self.padding)


class RandomDistortion:
    """
    Milder ElasticTransform, with alpha=4 and sigma=2.

    Parameters
    ----------
    p : float, default 0.2
        Probability of the change.
    """
    def __init__(self, p=0.2):
        self.t = ElasticTransform(alpha=4.0, sigma=2.0, p=p)

    def __call__(self, img):
        return self.t(img)


# --------------------------------------------
# Normalization / standard
# --------------------------------------------

class Normalize:
    """
    Shift and scale each channel: (x - mean) / (std + eps).

    With the statistics of the training set, the channels get about the mean 0 and the
    deviation 1. The statistics refer to values in [0, 1], after uint8 was divided by 255.

    Use it as the last step. The color transforms expect values in [0, 1] and clip to this
    range, which would destroy a normalized image.

    Parameters
    ----------
    mean, std : float or sequence of float
        One value for all channels, or one value per channel.
    eps : float, default 1e-6
        Added to std, so that a constant channel does not divide by 0.

    Raises
    ------
    ValueError
        When called with an image whose number of channels does not match mean or std.
    """
    def __init__(self, mean, std, eps=1e-6):
        # Kept on the host in full precision. The device and the dtype may change later, so
        # the call takes them from the image.
        self.mean = backend.to_device(mean, "cpu").astype(np.float64).reshape(-1, 1, 1)
        self.std = backend.to_device(std, "cpu").astype(np.float64).reshape(-1, 1, 1)
        self.eps = float(eps)

    def __call__(self, img):
        img = _as_float_img(img)
        xp = backend.get_array_module(img)
        channels = img.shape[-3]
        for name, values in (("mean", self.mean), ("std", self.std)):
            if len(values) not in (1, channels):
                raise ValueError(
                    f"Normalize got {len(values)} values of {name} for an image with "
                    f"{channels} channels. Pass one value, or one per channel."
                )
        mean = xp.asarray(self.mean, dtype=img.dtype)
        std = xp.asarray(self.std + self.eps, dtype=img.dtype)
        return (img - mean) / std


class RandomChannelDropout:
    """
    Replace one random channel by a constant. An image with one channel is only converted.

    Parameters
    ----------
    p : float, default 0.05
        Probability of the change.
    drop_value : float, default 0.0
        New value of the channel.
    """
    def __init__(self, p=0.05, drop_value=0.0):
        self.p = float(p)
        self.drop_value = float(drop_value)

    def __call__(self, img):
        img = _as_float_img(img)
        C, H, W = img.shape
        if C <= 1 or _rand() >= self.p:
            return img
        c = _randint(0, C)
        out = img.copy()
        out[c] = self.drop_value
        return out
