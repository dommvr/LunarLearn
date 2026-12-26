import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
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
# Argument Helpers
# ----------------------------

def _check_choice(name, value, allowed):
    """Return the value of an argument that must be one of the allowed names."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}, got {value!r}")
    return value


def _check_sampling(mode, padding="zeros"):
    """Return the arguments mode and padding of _grid_sample_chw after checking their names."""
    return (
        _check_choice("mode", mode, ("bilinear", "nearest")),
        _check_choice("padding", padding, ("zeros", "border")),
    )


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

    Raises:
        ValueError: If mode or padding has another value.
    """
    _check_sampling(mode, padding)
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
# Mixup Helpers
# ----------------------------

def _prepare_mix(X, Y, alpha, num_classes, to_float):
    """Check the arguments of a mix and return the samples, after to_float, and the labels."""
    if alpha < 0:
        raise ValueError(f"alpha must be at least 0, got {alpha}")
    Xd = X.data if isinstance(X, Tensor) else X
    Yd = Y.data if isinstance(Y, Tensor) else Y
    xp = backend.get_array_module(Xd, Yd)
    return to_float(xp.asarray(Xd)), _one_hot_if_needed(xp.asarray(Yd), num_classes)


def _like_input(out, original):
    """Return a mixed array in the container of the input, and a Tensor on its device."""
    if isinstance(original, Tensor):
        return Tensor(out, requires_grad=False, device=original.device)
    return out


def _mixup(X, Y, alpha, num_classes, to_float):
    """
    Blend a batch with a random permutation of itself: lambda A + (1 - lambda) A[perm].

    A stands for the samples X (N, ...) and for the labels Y, with the same lambda and perm.
    to_float converts the samples to the backend dtype. See mixup_batch.
    """
    Xd, Yd = _prepare_mix(X, Y, alpha, num_classes, to_float)
    if alpha > 0:
        xp = backend.get_array_module(Xd)
        lam = float(np.random.beta(alpha, alpha))
        perm = xp.asarray(_permutation(Xd.shape[0]), dtype=xp.int64)
        Xd = lam * Xd + (1 - lam) * Xd[perm]
        Yd = lam * Yd + (1 - lam) * Yd[perm]
    # alpha = 0 means lambda = 1. The formula would add 0 * X[perm], which is NaN where the
    # other sample is NaN, so the batch is returned as it is.
    return _like_input(Xd, X), _like_input(Yd, Y)


# ----------------------------
# Text Helpers
# ----------------------------

# A word is a run of letters and digits. An apostrophe or a hyphen between letters, and a dot or
# a comma between digits, belong to it: "isn't", "state-of-the-art" and "3.14" are single words.
_WORD = r"\w+(?:(?:['’-]|(?<=\d)[.,](?=\d))\w+)*"
_WORD_RE = re.compile(_WORD)
_TOKEN_RE = re.compile(rf"{_WORD}|\s+|[^\w\s]")  # every character is in exactly one token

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
        except ImportError as e:
            raise ImportError(
                "WordNetSynonyms requires nltk and the WordNet corpus.\n"
                'Run pip install "lunarlearn[data]" or use the small synonym dictionary.'
            ) from e
        self.wn = wn

    def get(self, word_lower):
        """Return unique lowercase synonyms, raising LookupError for a missing corpus."""
        if word_lower in self._cache:
            return self._cache[word_lower]

        out = []
        seen = set([word_lower])

        try:
            synsets = self.wn.synsets(word_lower)
        except LookupError as exc:
            raise LookupError('Missing WordNet corpus. Run nltk.download("wordnet").') from exc
        for syn in synsets:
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
    """
    Split a text into words, runs of white space and single punctuation marks.

    The tokens contain every character of the text, so simple_word_detokenize gives the same
    text again. An apostrophe or a hyphen inside a word belongs to it, like the point in a
    number: "isn't 3.14!" gives ["isn't", " ", "3.14", "!"].

    Args:
        text (str): Any text.

    Returns:
        list of str: Tokens in the order of the text.
    """
    return _TOKEN_RE.findall(text)


def simple_word_detokenize(tokens):
    """
    Join the tokens of simple_word_tokenize.

    The spacing comes from the tokens. A space is added only between two tokens in a row that
    both contain letters or digits: the tokenizer never returns such a pair, so one of them was
    inserted.

    Args:
        tokens (list of str): Tokens, including those with white space.

    Returns:
        str: Text.
    """
    out = []
    for i, token in enumerate(tokens):
        # Not _is_word, because a synonym may have several words, e.g. "very quick".
        if i > 0 and re.search(r"\w", token) and re.search(r"\w", tokens[i - 1]):
            out.append(" ")
        out.append(token)
    return "".join(out)


def _is_word(tok):
    return _WORD_RE.fullmatch(tok) is not None


def _word_positions(tokens):
    """Return the positions of the words in a list of tokens."""
    return [i for i, token in enumerate(tokens) if _is_word(token)]


def _delete_tokens(tokens, dropped):
    """
    Remove the words at the given positions, each with the white space on one side.

    This is the space before the word, so that a comma or a bracket after it stays in place.
    The space after it goes instead if there is none before it, e.g. at the start of the text,
    or if the space before it is a line break.
    """
    out, skip_space = [], False
    for i, token in enumerate(tokens):
        if i in dropped:
            space_after = i + 1 < len(tokens) and tokens[i + 1].isspace()
            if out and out[-1].isspace() and not (space_after and "\n" in out[-1]):
                out.pop()
            else:
                skip_space = True
            continue
        if not (skip_space and token.isspace()):
            out.append(token)
        skip_space = False
    return out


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

def _as_xp(x, dtype=None):
    """Return x as an array on its own device, by default in the backend dtype."""
    xp = backend.get_array_module(x)
    return xp.asarray(x, dtype=backend.DTYPE if dtype is None else dtype)


def _ensure_2d(X):
    """Return the table X (N, F) as an array on its own device."""
    X = backend.get_array_module(X).asarray(X)
    if X.ndim != 2:
        raise ValueError(
            f"Expected a table X with shape (N, F), got {X.shape}. "
            "Use X[:, None] for N rows with one feature."
        )
    return X


def _ensure_row(x, dtype, owner):
    """Return one row (F,) as an array on its own device."""
    x = _as_xp(x, dtype)
    if x.ndim != 1:
        raise ValueError(f"{owner} expects one row x with shape (F,), got {x.shape}")
    return x


def _per_feature(values, name, x):
    """
    Return numbers kept on the host, one for all features or one per feature, for a row x (F,).

    Without the check, three numbers would turn a row with one feature into three features.
    """
    if values.ndim > 1 or values.size not in (1, x.size):
        raise ValueError(
            f"{name} has the shape {values.shape} for a row with {x.size} features. "
            "Pass one number, or one per feature."
        )
    return backend.get_array_module(x).asarray(values, dtype=x.dtype)


# Largest number of elements in a temporary array of _neighbor_indices. Small blocks fit into the
# cache of the CPU, and large ones keep the number of kernels low on the GPU.
_CPU_BLOCK_SIZE = 2**18
_GPU_BLOCK_SIZE = 2**22


def _sample_indices_weighted(weights, n):
    """
    Draw n row numbers with replacement, with probabilities proportional to the weights (N,).

    Negative weights count as 0. If all are 0, every row has the same chance. The numbers are
    drawn on the host and returned as a NumPy array.
    """
    w = np.maximum(backend.to_device(weights, "cpu").astype(np.float64), 0)
    s = w.sum()
    if s <= 0:
        # fallback uniform
        return np.random.randint(0, len(w), size=int(n))
    return np.random.choice(len(w), size=int(n), replace=True, p=w / s)


def _neighbor_indices(A, B, k, own):
    """
    Return the k nearest rows of B (N, F) for every row of A (M, F), from the closest one.

    Args:
        A, B (array): Rows with finite numbers, on the same device.
        k (int): Number of neighbours. There are at most N - 1.
        own (array): Row numbers (M,) of A in B. A row is not its own neighbour. It is skipped
            by its number, because another row at the same place has the distance 0 too.

    Returns:
        array: Row numbers in B with the shape (M, min(k, N - 1)). Of rows at the same distance
        the one with the lower number comes first.
    """
    xp = backend.get_array_module(A)
    # distances squared: d(i,j) = ||Ai - Bj||^2. The differences would need an array (M, N, F),
    # which can be larger than the memory, so they are computed for a block of rows at a time.
    size = _GPU_BLOCK_SIZE if backend.device_of(A) == "gpu" else _CPU_BLOCK_SIZE
    rows = max(1, size // max(1, B.size))
    d2 = xp.empty((len(A), len(B)), dtype=A.dtype)
    for i in range(0, len(A), rows):
        dif = A[i:i+rows, None, :] - B[None, :, :]
        dif *= dif
        d2[i:i+rows] = dif.sum(axis=2)
    d2[xp.arange(len(A)), own] = xp.inf
    return xp.argsort(d2, axis=1, kind="stable")[:, :min(int(k), len(B) - 1)]


# ----------------------------
# Time Helpers
# ----------------------------

def _ensure_ct(x):
    """
    Accepts (T,), (C,T). Returns (C,T).
    """
    x = backend.get_array_module(x).asarray(x)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x
    raise ValueError(f"Expected a time series x with shape (T,) or (C, T), got {x.shape}")


def _restore_shape(x_ct, original_ndim):
    if original_ndim == 1:
        return x_ct[0]
    return x_ct


def _interp1d_ct(x_ct, t_src, mode="linear"):
    """
    Read a series at the given times.

    Args:
        x_ct (array): Series (C, T).
        t_src (array): Times (Tout,) in [0, T - 1], where point i of the series has the time i.
        mode (str): "linear" or "nearest".

    Returns:
        array: Values (C, Tout).
    """
    xp = backend.get_array_module(x_ct)
    T = x_ct.shape[1]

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
    Return the moving average of a series: the mean of k points around each one.

    The window of point i starts k // 2 points before it. The ends are extended by a mirror
    image without the edge point, see _reflect_pad, so k may be larger than the series.

    Args:
        v (array): Series (T,), floating point.
        k (int): Number of averaged points. k <= 1 changes nothing.

    Returns:
        array: Averages (T,) in the dtype of v and on its device.
    """
    xp = backend.get_array_module(v)
    T = int(v.shape[0])
    k = int(k)
    if k <= 1 or T < 2:
        return v
    # k // 2 points before the series and k - 1 - k // 2 after it give T windows of k points,
    # also for an even k, which needs one point less on the right.
    p = _reflect_pad(v, k // 2, axis=0)[:T + k - 1]
    # With c[i] = p[0] + .. + p[i-1], and so c[0] = 0, the sum of k points from i is
    # c[i+k] - c[i]. Without the zero the first window would be missing.
    c = xp.concatenate([xp.zeros(1, dtype=v.dtype), xp.cumsum(p)])  # (T + k,)
    return (c[k:] - c[:-k]) / k
