import lunarlearn.core.backend.backend as backend
import numpy as np
import re


# ----------------------------
# Random Helpers
# ----------------------------
# All parameters are drawn on the host with the global NumPy generator, which
# backend.set_seed seeds on every device. A seed then gives the same augmentation on CPU
# and GPU, and no draw has to wait for the GPU.

def _rand():
    """Return a float drawn uniformly from [0, 1)."""
    return float(np.random.rand())


def _uniform(low, high):
    """Return a float drawn uniformly from [low, high)."""
    return float(np.random.uniform(low, high))


def _randint(low, high=None):
    """Return an integer drawn uniformly from [low, high), or from [0, low) without high."""
    return int(np.random.randint(int(low), int(high) if high is not None else None))


def _choice(seq):
    """Return an element of a non-empty sequence, each with the same probability."""
    if len(seq) == 0:
        raise ValueError("cannot choose from empty sequence")
    return seq[_randint(0, len(seq))]


def _permutation(n):
    """Return the numbers 0..n-1 in random order, as a list of integers."""
    return np.random.permutation(int(n)).tolist()


# ----------------------------
# Image Helpers
# ----------------------------

def _as_float_img(x):
    """
    Prepare an image, or a batch of images, for a transform.

    The result always has the backend dtype, so that images changed by a random transform
    and images left alone can be stacked into one batch.

    Args:
        x (array): Image of any shape. uint8 is divided by 255, which maps 0..255 to [0, 1].
            Floating-point values are only cast.

    Returns:
        array: Image in the backend dtype, on the device of x. If x already has this dtype,
        it is returned without a copy, so a transform must not write to the result.

    Raises:
        ValueError: If x has another dtype. The range of its values is then unknown.
    """
    xp = backend.get_array_module(x)
    x = xp.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(backend.DTYPE) / 255
    if x.dtype.kind != "f":
        raise ValueError(
            f"Images must be uint8 (0..255) or floating point ([0, 1]), got {x.dtype}. "
            "Convert the image first, e.g. with img.astype('uint8')."
        )
    return x.astype(backend.DTYPE, copy=False)


def _clamp01(x):
    xp = backend.get_array_module(x)
    return xp.clip(x, 0.0, 1.0)


# The geometry helpers below take an image that _as_float_img has already prepared.

def _grid_sample_chw(img, grid_y, grid_x, mode="bilinear", padding="zeros"):
    """
    Read an image at the given coordinates, like grid_sample in PyTorch.

    "nearest" takes the closest pixel. "bilinear" takes the four pixels around the point,
    with weights (1 - |dy|) * (1 - |dx|), where dy and dx are the distances to the pixel.

    Args:
        img (array): Floating-point image (C, H, W).
        grid_y, grid_x (array): Coordinates (Hout, Wout) in pixels of img.
        mode (str): "bilinear" or "nearest".
        padding (str): Value of pixels outside the image: "border" repeats the closest edge
            pixel, "zeros" uses 0. Between an edge pixel and the outside, "zeros" gives
            a smooth transition to 0.

    Returns:
        array: Image (C, Hout, Wout).
    """
    xp = backend.get_array_module(img, grid_y, grid_x)
    C, H, W = img.shape

    # With "zeros", a border of one zero pixel stands for everything outside the image. Every
    # index is then limited to the bordered image, so each neighbour outside reads 0 on its
    # own, without a mask for each of the four neighbours.
    edge = 0 if padding == "border" else 1
    pixels = (pad_chw(img, edge) if edge else img).reshape(C, -1)  # (C, H*W)
    row = W + 2*edge

    def rows(yy):
        """Return the position of the first pixel of each row in the flat image."""
        return (xp.clip(yy, -edge, H - 1 + edge) + edge) * row

    def columns(xx):
        return xp.clip(xx, -edge, W - 1 + edge) + edge

    if mode == "nearest":
        index = rows(xp.rint(grid_y).astype(xp.int64)) + columns(xp.rint(grid_x).astype(xp.int64))
        return xp.take(pixels, index, axis=1)  # (C, Hout, Wout)

    # bilinear
    y0 = xp.floor(grid_y).astype(xp.int64)
    x0 = xp.floor(grid_x).astype(xp.int64)

    wy = grid_y - y0.astype(grid_y.dtype)
    wx = grid_x - x0.astype(grid_x.dtype)

    top, bottom = rows(y0), rows(y0 + 1)
    left, right = columns(x0), columns(x0 + 1)

    return (
        xp.take(pixels, top + left, axis=1) * ((1 - wy) * (1 - wx))
        + xp.take(pixels, top + right, axis=1) * ((1 - wy) * wx)
        + xp.take(pixels, bottom + left, axis=1) * (wy * (1 - wx))
        + xp.take(pixels, bottom + right, axis=1) * (wy * wx)
    )


def resize_chw(img, out_h, out_w, mode="bilinear"):
    """
    Resize a floating-point image (C, H, W) to (C, out_h, out_w).

    The corner pixels of the input and of the output are at the same places, as in
    interpolate(align_corners=True) in PyTorch.
    """
    xp = backend.get_array_module(img)
    C, H, W = img.shape
    yy = xp.linspace(0, H - 1, int(out_h), dtype=img.dtype)
    xx = xp.linspace(0, W - 1, int(out_w), dtype=img.dtype)
    grid_y, grid_x = xp.meshgrid(yy, xx, indexing="ij")
    return _grid_sample_chw(img, grid_y, grid_x, mode=mode, padding="border")


def center_crop_chw(img, crop_h, crop_w):
    """
    Return the middle (C, crop_h, crop_w) of an image (C, H, W), as a view.

    Raises:
        ValueError: If the crop is larger than the image.
    """
    C, H, W = img.shape
    ch, cw = int(crop_h), int(crop_w)
    if ch > H or cw > W:
        raise ValueError(
            f"The crop size ({ch}, {cw}) is larger than the image ({H}, {W}). "
            "Use a smaller crop or resize the image first."
        )
    y0 = (H - ch) // 2
    x0 = (W - cw) // 2
    return img[:, y0:y0+ch, x0:x0+cw]


def pad_chw(img, pad, value=0.0):
    """
    Surround an image (C, H, W) with a constant value.

    pad is the width on every side, or a tuple (top, bottom, left, right).
    """
    xp = backend.get_array_module(img)
    C, H, W = img.shape
    if isinstance(pad, int):
        pt = pb = pl = pr = pad
    else:
        pt, pb, pl, pr = pad
    out = xp.full((C, H+pt+pb, W+pl+pr), value, dtype=img.dtype)
    out[:, pt:pt+H, pl:pl+W] = img
    return out


def _matrix_around_center(a, b, c, d, height, width, dx=0.0, dy=0.0):
    """
    Return the 2x3 matrix that applies [[a, b], [c, d]] around the center of an image.

    It maps an output pixel p = (x, y) to the input point center + A (p - center) + (dx, dy).
    The matrix is a list of floats: it has only six numbers, so the host computes it.
    """
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return [
        [a, b, cx + dx - a*cx - b*cy],
        [c, d, cy + dy - c*cx - d*cy],
    ]


def affine_chw(img, M, out_h=None, out_w=None, mode="bilinear", padding="zeros"):
    """
    Warp a floating-point image (C, H, W) with an affine map.

    Args:
        img (array): Image (C, H, W).
        M (list or array): 2x3 matrix that maps an output pixel (x, y, 1) to the point (x, y)
            of the input it is read from. An object therefore moves by the inverse map.
        out_h, out_w (int, optional): Size of the output, by default that of the input.
        mode, padding (str): See _grid_sample_chw.

    Returns:
        array: Image (C, out_h, out_w).
    """
    xp = backend.get_array_module(img)
    # Plain floats keep the dtype of the coordinates and work with arrays on both devices.
    M = backend.to_device(M, "cpu").tolist()
    C, H, W = img.shape
    if out_h is None:
        out_h = H
    if out_w is None:
        out_w = W

    ys = xp.arange(int(out_h), dtype=img.dtype)
    xs = xp.arange(int(out_w), dtype=img.dtype)
    yy, xx = xp.meshgrid(ys, xs, indexing="ij")

    x_in = M[0][0]*xx + M[0][1]*yy + M[0][2]
    y_in = M[1][0]*xx + M[1][1]*yy + M[1][2]
    return _grid_sample_chw(img, y_in, x_in, mode=mode, padding=padding)


def perspective_chw(img, Hm, out_h=None, out_w=None, mode="bilinear", padding="zeros"):
    """
    Warp a floating-point image (C, H, W) with a homography.

    Hm is a 3x3 matrix (list or array). With (u, v, s) = Hm (x, y, 1), the output pixel (x, y)
    is read from the input point (u / s, v / s). The other arguments are those of affine_chw.
    """
    xp = backend.get_array_module(img)
    Hm = backend.to_device(Hm, "cpu").tolist()
    C, H, W = img.shape
    if out_h is None:
        out_h = H
    if out_w is None:
        out_w = W

    ys = xp.arange(int(out_h), dtype=img.dtype)
    xs = xp.arange(int(out_w), dtype=img.dtype)
    yy, xx = xp.meshgrid(ys, xs, indexing="ij")

    denom = Hm[2][0]*xx + Hm[2][1]*yy + Hm[2][2]
    x_in = (Hm[0][0]*xx + Hm[0][1]*yy + Hm[0][2]) / denom
    y_in = (Hm[1][0]*xx + Hm[1][1]*yy + Hm[1][2]) / denom
    return _grid_sample_chw(img, y_in, x_in, mode=mode, padding=padding)


# homography helper (DLT)
def _homography_from_4pts(dst_pts, src_pts, dtype=np.float64):
    """
    Return the 3x3 homography that maps four output points to four input points.

    Each pair (x, y) -> (u, v) gives two linear equations for the entries h of the matrix:
        u = (h0 x + h1 y + h2) / (h6 x + h7 y + 1)
        v = (h3 x + h4 y + h5) / (h6 x + h7 y + 1)
    The system is only 8x8, so NumPy solves it on the host. It uses float64, because the
    products x*u reach the square of the image size.

    Args:
        dst_pts, src_pts (list): Four pairs (x, y) of the output and (u, v) of the input.
            No three points may lie on one line.
        dtype (dtype): Dtype of the result.

    Returns:
        numpy.ndarray: Matrix (3, 3) with 1 in the last entry.
    """
    A = []
    b = []
    for (x, y), (u, v) in zip(dst_pts, src_pts, strict=True):
        A.append([x, y, 1, 0, 0, 0, -x*u, -y*u])
        A.append([0, 0, 0, x, y, 1, -x*v, -y*v])
        b.append(u)
        b.append(v)
    h = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3).astype(dtype)


def _gaussian_kernel1d(sigma, radius):
    """Return the weights exp(-x^2 / (2 sigma^2)) for |x| <= radius, with the sum 1 (NumPy)."""
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(xs**2) / (2.0 * sigma * sigma))
    return k / k.sum()


def _reflect_pad(img, r, axis):
    """
    Extend an axis by r pixels on both sides with a mirror image that omits the edge pixel.

    For [a, b, c] and r = 2 the result is [c, b, a, b, c, b, a]. If r reaches beyond the
    image, the reflection goes on back and forth with the period 2(n - 1), as in np.pad.
    An axis with one pixel repeats it. Every added value is a pixel of the image, so a blur
    keeps a constant image constant.
    """
    xp = backend.get_array_module(img)
    n = img.shape[axis]
    period = max(1, 2 * (n - 1))
    index = np.arange(-r, n + r) % period
    index = np.minimum(index, period - index) if n > 1 else index  # 0, 1, .., n-1, .., 1
    return xp.take(img, xp.asarray(index), axis=axis)


def _conv1d_h(img, k):
    """
    Convolve the rows of (C, H, W) with an odd NumPy kernel. Borders are reflected.

    Position i of the kernel multiplies the whole image shifted by i pixels:
        out = sum_i k[i] * pad[:, :, i:i+W]
    This takes 2r + 1 array operations, instead of one for each of the W columns.
    """
    W = img.shape[2]
    pad = _reflect_pad(img, len(k) // 2, axis=2)
    out = float(k[0]) * pad[:, :, :W]
    for i in range(1, len(k)):
        out += float(k[i]) * pad[:, :, i:i+W]
    return out


def _conv1d_v(img, k):
    """Convolve the columns of (C, H, W) in the same way as _conv1d_h the rows."""
    H = img.shape[1]
    pad = _reflect_pad(img, len(k) // 2, axis=1)
    out = float(k[0]) * pad[:, :H, :]
    for i in range(1, len(k)):
        out += float(k[i]) * pad[:, i:i+H, :]
    return out


# ----------------------------
# Label Helpers
# ----------------------------

def _one_hot_if_needed(y, num_classes=None):
    """
    Return labels that can be averaged, as mixup and cutmix do.

    The mean of the class numbers 0 and 3 is close to class 1 or 2, which has nothing to do
    with either image. The mean of their one-hot vectors is a probability of both classes.
    The number of classes is never guessed: a batch does not have to contain the last class,
    and batches would get vectors of different lengths.

    Args:
        y (array): Class numbers (N,), one-hot or soft labels (N, K). Without num_classes also
            any other floating-point targets, e.g. of a regression.
        num_classes (int, optional): Number of classes K. Required for integer labels.

    Returns:
        array: Labels in the backend dtype on the device of y: (N, K) with num_classes,
        otherwise in the shape of y.

    Raises:
        ValueError: If y is an integer array and num_classes is None, if a class number is
            outside [0, num_classes), or if y has another shape than described.
    """
    xp = backend.get_array_module(y)
    y = xp.asarray(y)
    is_float = y.dtype.kind == "f"
    if num_classes is None:
        if not is_float:
            raise ValueError(
                f"Labels of the dtype {y.dtype} cannot be mixed, because a mean of class "
                "numbers is not a class. Pass num_classes, or floating-point one-hot labels."
            )
        return y.astype(backend.DTYPE, copy=False)

    num_classes = int(num_classes)
    if y.ndim == 2 and y.shape[1] == num_classes:
        return y.astype(backend.DTYPE, copy=False)
    if y.ndim != 1 or is_float:
        raise ValueError(
            f"With num_classes={num_classes}, labels must be integers of shape (N,) or "
            f"vectors of shape (N, {num_classes}), got {y.dtype} of shape {y.shape}."
        )
    # Indexing would accept -1 as the last class, and CuPy any number.
    for label in (int(y.min()), int(y.max())) if y.size else ():
        if not 0 <= label < num_classes:
            raise ValueError(
                f"Class numbers must be in the range [0, {num_classes}), got {label}. "
                "Correct the labels or num_classes."
            )
    return xp.eye(num_classes, dtype=backend.DTYPE)[y.astype(xp.int64)]


# ----------------------------
# Text Helpers
# ----------------------------

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)  # words + punctuation tokens

_KEY_NEIGHBORS = {
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujbn", "j": "huikmn", "k": "jiolm", "l": "kop",
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy",
    "y": "tghu", "u": "yhjik", "i": "ujklo", "o": "iklp", "p": "ol",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

# Synonym providers
_DEFAULT_SYNONYMS = {
    # tiny built-in map (extend as you want)
    "good": ["great", "nice", "solid", "decent"],
    "bad": ["awful", "poor", "terrible"],
    "small": ["tiny", "little", "compact"],
    "big": ["large", "huge", "massive"],
    "fast": ["quick", "rapid", "speedy"],
    "slow": ["sluggish", "lazy", "gradual"],
    "happy": ["glad", "cheerful", "pleased"],
    "sad": ["unhappy", "down", "upset"],
    "angry": ["mad", "furious", "irritated"],
    "smart": ["clever", "bright", "sharp"],
    "hard": ["difficult", "tough", "challenging"],
    "easy": ["simple", "trivial", "effortless"],
    "buy": ["purchase", "acquire"],
    "sell": ["trade", "vendor"],
    "make": ["create", "build", "produce"],
    "use": ["utilize", "apply"],
    "help": ["assist", "aid", "support"],
    "important": ["critical", "key", "essential"],
}


class SynonymProvider:
    def get(self, word_lower):
        raise NotImplementedError


class SmallSynonyms(SynonymProvider):
    def __init__(self, mapping=None):
        self.map = mapping if mapping is not None else _DEFAULT_SYNONYMS

    def get(self, word_lower):
        return self.map.get(word_lower, [])


class WordNetSynonyms(SynonymProvider):
    """
    Optional WordNet synonyms via NLTK.
    This does NOT download anything. If WordNet isn't available, raises a clear error.
    """
    def __init__(self, max_synonyms=8, keep_single_word=True):
        self.max_synonyms = int(max_synonyms)
        self.keep_single_word = bool(keep_single_word)
        self._cache = {}
        try:
            from nltk.corpus import wordnet as wn  # optional dependency
        except Exception as e:
            raise ImportError(
                "WordNetSynonyms requires nltk and the WordNet corpus.\n"
                "Install nltk and ensure wordnet data is available, or use synonyms='small'."
            ) from e
        self.wn = wn

    def get(self, word_lower):
        if word_lower in self._cache:
            return self._cache[word_lower]

        out = []
        seen = set([word_lower])

        for syn in self.wn.synsets(word_lower):
            for lemma in syn.lemmas():
                w = lemma.name().replace("_", " ").lower()
                if self.keep_single_word and (" " in w):
                    continue
                if w not in seen:
                    seen.add(w)
                    out.append(w)
                    if len(out) >= self.max_synonyms:
                        break
            if len(out) >= self.max_synonyms:
                break

        self._cache[word_lower] = out
        return out


def _resolve_synonyms(synonyms):
    """
    synonyms can be:
      - "small" / "wordnet"
      - dict mapping str->list[str]
      - SynonymProvider
      - None (defaults to "small")
    """
    if synonyms is None or synonyms == "small":
        return SmallSynonyms()
    if synonyms == "wordnet":
        return WordNetSynonyms()
    if isinstance(synonyms, dict):
        return SmallSynonyms(mapping=synonyms)
    if isinstance(synonyms, SynonymProvider):
        return synonyms
    raise TypeError("synonyms must be 'small', 'wordnet', a dict, or a SynonymProvider")


def simple_word_tokenize(text):
    return _WORD_RE.findall(text)


def simple_word_detokenize(tokens):
    # minimal detok: no space before punctuation
    out = []
    for t in tokens:
        if not out:
            out.append(t)
            continue
        if re.match(r"[^\w\s]", t):  # punctuation token
            out[-1] = out[-1] + t
        else:
            out.append(" " + t)
    return "".join(out)


def _is_word(tok):
    return bool(re.match(r"^\w+$", tok))


def _normalize_whitespace(s):
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n\s+", "\n", s)
    return s.strip()


def _typo_char(c):
    lo = c.lower()
    neigh = _KEY_NEIGHBORS.get(lo, "")
    if neigh:
        rep = neigh[_randint(0, len(neigh))]
        return rep.upper() if c.isupper() else rep
    return c


# ----------------------------
# Tabular Helpers
# ----------------------------

def _is_xp_array(x):
    return hasattr(x, "shape") and hasattr(x, "dtype")


def _as_xp(x, dtype=None):
    xp = backend.xp
    if dtype is None:
        dtype = backend.DTYPE
    return xp.asarray(x, dtype=dtype)


def _ensure_2d(X):
    xp = backend.xp
    X = xp.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError("Expected X to have shape (N,F)")
    return X


def _safe_std(X, axis=0, eps=1e-8):
    xp = backend.xp
    s = xp.std(X, axis=axis)
    return xp.maximum(s, xp.asarray(eps, dtype=X.dtype))


def _unique_counts_1d(a):
    xp = backend.xp
    # works for ints/strings not supported; for categorical use encoded ints
    a = xp.asarray(a)
    u = xp.unique(a)
    counts = xp.zeros((u.shape[0],), dtype=xp.int64)
    for i in range(int(u.shape[0])):
        counts[i] = xp.sum(a == u[i])
    return u, counts


def _sample_indices_weighted(weights, n):
    xp = backend.xp
    # weights: (N,) nonnegative
    w = xp.asarray(weights, dtype=backend.DTYPE)
    w = xp.maximum(w, 0)
    s = float(w.sum())
    if s <= 0:
        # fallback uniform
        return xp.random.randint(0, int(w.shape[0]), size=(int(n),))
    p = w / s
    # xp.random.choice supports p for numpy; cupy supports too in most builds
    return xp.random.choice(int(w.shape[0]), size=(int(n),), replace=True, p=p)


def _knn_indices(A, k=5):
    """
    KNN within A itself (A: (M,F)) using brute-force L2.
    Returns neighbor indices (M,k) excluding self.
    Playground-friendly, not speed-champion.
    """
    xp = backend.xp
    A = _ensure_2d(A)
    M = int(A.shape[0])
    # distances squared: (M,M)
    # d(i,j) = ||Ai - Aj||^2
    dif = A[:, None, :] - A[None, :, :]
    d2 = xp.sum(dif * dif, axis=2)
    # exclude self by setting diag to +inf
    inf = xp.asarray(1e30, dtype=d2.dtype)
    d2 = d2 + xp.eye(M, dtype=d2.dtype) * inf
    nn = xp.argsort(d2, axis=1)[:, :int(k)]
    return nn


# ----------------------------
# Time Helpers
# ----------------------------

def _ensure_ct(x):
    """
    Accepts (T,), (C,T). Returns (C,T).
    """
    xp = backend.xp
    x = xp.asarray(x)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x
    raise ValueError("Expected time series x to have shape (T,) or (C,T)")


def _restore_shape(x_ct, original_ndim):
    if original_ndim == 1:
        return x_ct[0]
    return x_ct


def _linspace(dtype, start, stop, num):
    xp = backend.xp
    return xp.linspace(dtype(type(start))(start), dtype(type(stop))(stop), int(num), dtype=dtype)


def _interp1d_ct(x_ct, t_src, mode="linear"):
    """
    x_ct: (C,T)
    t_src: (Tout,) float indices in [0, T-1]
    Returns: (C,Tout) sampled from x_ct
    """
    xp = backend.xp
    C, T = x_ct.shape
    Tout = int(t_src.shape[0])

    if mode == "nearest":
        idx = xp.rint(t_src).astype(xp.int64)
        idx = xp.clip(idx, 0, T - 1)
        return x_ct[:, idx]

    # linear interpolation
    t0 = xp.floor(t_src).astype(xp.int64)
    t1 = xp.clip(t0 + 1, 0, T - 1)
    t0 = xp.clip(t0, 0, T - 1)

    w = (t_src - t0.astype(t_src.dtype))[None, :]  # (1,Tout)

    x0 = x_ct[:, t0]  # (C,Tout)
    x1 = x_ct[:, t1]
    return (1.0 - w) * x0 + w * x1


def _smooth1d(v, k=9):
    """
    Simple box smoothing. v: (T,) float
    """
    xp = backend.xp
    T = int(v.shape[0])
    k = int(k)
    if k <= 1 or T < 2:
        return v
    r = k // 2
    # pad by reflection
    left = v[1:r+1][::-1] if r > 0 else v[:0]
    right = v[-r-1:-1][::-1] if r > 0 else v[:0]
    p = xp.concatenate([left, v, right], axis=0)
    # box filter
    c = xp.cumsum(p, axis=0)
    out = (c[k:] - c[:-k]) / float(k)
    # out length: len(p)-k = T + 2r - k + 1 = T
    return out.astype(v.dtype)