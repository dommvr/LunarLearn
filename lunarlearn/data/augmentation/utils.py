import lunarlearn.core.backend.backend as backend
import re


# ----------------------------
# Image Helpers
# ----------------------------

def _as_float_img(x, dtype=None):
    xp = backend.xp
    if dtype is None:
        dtype = x.dtype if hasattr(x, "dtype") else backend.DTYPE
    x = xp.asarray(x, dtype=dtype)
    return x


def _clamp01(x):
    xp = backend.xp
    return xp.clip(x, 0.0, 1.0)


def _grid_sample_chw(img, grid_y, grid_x, mode="bilinear", padding="zeros"):
    """
    img: (C,H,W)
    grid_y, grid_x: (Hout, Wout) float coords in source pixel space
    """
    xp = backend.xp
    C, H, W = img.shape
    Hout, Wout = grid_y.shape

    if mode == "nearest":
        yi = xp.rint(grid_y).astype(xp.int64)
        xi = xp.rint(grid_x).astype(xp.int64)
        if padding == "border":
            yi = xp.clip(yi, 0, H - 1)
            xi = xp.clip(xi, 0, W - 1)
            out = img[:, yi, xi]
            return out
        else:
            valid = (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            yi2 = xp.clip(yi, 0, H - 1)
            xi2 = xp.clip(xi, 0, W - 1)
            out = img[:, yi2, xi2]
            out = out * valid[None, :, :]
            return out

    # bilinear
    y0 = xp.floor(grid_y).astype(xp.int64)
    x0 = xp.floor(grid_x).astype(xp.int64)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = grid_y - y0.astype(grid_y.dtype)
    wx = grid_x - x0.astype(grid_x.dtype)

    def sample(yy, xx):
        if padding == "border":
            yy = xp.clip(yy, 0, H - 1)
            xx = xp.clip(xx, 0, W - 1)
            return img[:, yy, xx], None
        else:
            valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            yy2 = xp.clip(yy, 0, H - 1)
            xx2 = xp.clip(xx, 0, W - 1)
            v = img[:, yy2, xx2]
            return v, valid

    Ia, va = sample(y0, x0)
    Ib, vb = sample(y0, x1)
    Ic, vc = sample(y1, x0)
    Id, vd = sample(y1, x1)

    wa = (1 - wy) * (1 - wx)
    wb = (1 - wy) * wx
    wc = wy * (1 - wx)
    wd = wy * wx

    out = Ia * wa[None, :, :] + Ib * wb[None, :, :] + Ic * wc[None, :, :] + Id * wd[None, :, :]

    if padding != "border":
        va = va.astype(out.dtype)
        vb = vb.astype(out.dtype)
        vc = vc.astype(out.dtype)
        vd = vd.astype(out.dtype)
        out = out * (va[None]*wa[None] + vb[None]*wb[None] + vc[None]*wc[None] + vd[None]*wd[None] > 0).astype(out.dtype)

    return out


def resize_chw(img, out_h, out_w, mode="bilinear"):
    xp = backend.xp
    img = _as_float_img(img)
    C, H, W = img.shape
    yy = xp.linspace(0, H - 1, int(out_h), dtype=img.dtype)
    xx = xp.linspace(0, W - 1, int(out_w), dtype=img.dtype)
    grid_y, grid_x = xp.meshgrid(yy, xx, indexing="ij")
    return _grid_sample_chw(img, grid_y, grid_x, mode=mode, padding="border")


def center_crop_chw(img, crop_h, crop_w):
    img = _as_float_img(img)
    C, H, W = img.shape
    ch, cw = int(crop_h), int(crop_w)
    y0 = max(0, (H - ch) // 2)
    x0 = max(0, (W - cw) // 2)
    return img[:, y0:y0+ch, x0:x0+cw]


def pad_chw(img, pad, value=0.0):
    xp = backend.xp
    img = _as_float_img(img)
    C, H, W = img.shape
    if isinstance(pad, int):
        pt = pb = pl = pr = pad
    else:
        pt, pb, pl, pr = pad
    out = xp.full((C, H+pt+pb, W+pl+pr), value, dtype=img.dtype)
    out[:, pt:pt+H, pl:pl+W] = img
    return out


def affine_chw(img, M, out_h=None, out_w=None, mode="bilinear", padding="zeros"):
    """
    M: 2x3 mapping output -> input (pixel space)
    """
    xp = backend.xp
    img = _as_float_img(img)
    C, H, W = img.shape
    if out_h is None:
        out_h = H
    if out_w is None:
        out_w = W

    ys = xp.arange(int(out_h), dtype=img.dtype)
    xs = xp.arange(int(out_w), dtype=img.dtype)
    yy, xx = xp.meshgrid(ys, xs, indexing="ij")

    x_in = M[0,0]*xx + M[0,1]*yy + M[0,2]
    y_in = M[1,0]*xx + M[1,1]*yy + M[1,2]
    return _grid_sample_chw(img, y_in, x_in, mode=mode, padding=padding)


def perspective_chw(img, Hm, out_h=None, out_w=None, mode="bilinear", padding="zeros"):
    """
    Hm: 3x3 homography mapping output -> input (pixel space)
    """
    xp = backend.xp
    img = _as_float_img(img)
    C, H, W = img.shape
    if out_h is None:
        out_h = H
    if out_w is None:
        out_w = W

    ys = xp.arange(int(out_h), dtype=img.dtype)
    xs = xp.arange(int(out_w), dtype=img.dtype)
    yy, xx = xp.meshgrid(ys, xs, indexing="ij")

    denom = Hm[2,0]*xx + Hm[2,1]*yy + Hm[2,2]
    x_in = (Hm[0,0]*xx + Hm[0,1]*yy + Hm[0,2]) / denom
    y_in = (Hm[1,0]*xx + Hm[1,1]*yy + Hm[1,2]) / denom
    return _grid_sample_chw(img, y_in, x_in, mode=mode, padding=padding)


# homography helper (DLT)
def _homography_from_4pts(dst_pts, src_pts, dtype):
    xp = backend.xp
    # dst_pts: (x,y) output, src_pts: (x,y) input
    A = []
    b = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        A.append([x, y, 1, 0, 0, 0, -x*u, -y*u])
        A.append([0, 0, 0, x, y, 1, -x*v, -y*v])
        b.append(u)
        b.append(v)
    A = xp.asarray(A, dtype=dtype)
    b = xp.asarray(b, dtype=dtype).reshape(-1, 1)

    # solve A h = b
    # h: (8,1), last element is 1
    h = xp.linalg.solve(A, b).reshape(-1)
    Hm = xp.asarray([[h[0], h[1], h[2]],
                     [h[3], h[4], h[5]],
                     [h[6], h[7], 1.0]], dtype=dtype)
    return Hm


def _gaussian_kernel1d(sigma, radius, dtype):
    xp = backend.xp
    xs = xp.arange(-radius, radius + 1, dtype=dtype)
    k = xp.exp(-(xs**2) / (2.0 * sigma * sigma))
    k = k / xp.sum(k)
    return k


def _conv1d_h(img, k):
    xp = backend.xp
    C, H, W = img.shape
    r = int((k.shape[0] - 1) // 2)
    pad = pad_chw(img, (0, 0, r, r), value=0.0)
    out = xp.zeros_like(img)
    for i in range(W):
        window = pad[:, :, i:i+2*r+1]  # (C,H,K)
        out[:, :, i] = xp.sum(window * k[None, None, :], axis=2)
    return out


def _conv1d_v(img, k):
    xp = backend.xp
    C, H, W = img.shape
    r = int((k.shape[0] - 1) // 2)
    pad = pad_chw(img, (r, r, 0, 0), value=0.0)
    out = xp.zeros_like(img)
    for i in range(H):
        window = pad[:, i:i+2*r+1, :]  # (C,K,W)
        out[:, i, :] = xp.sum(window * k[None, :, None], axis=1)
    return out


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


def _rand():
    xp = backend.xp
    return float(xp.random.rand())


def _randint(low, high=None):
    xp = backend.xp
    # xp.random.randint matches numpy/cupy
    return int(xp.random.randint(int(low), int(high) if high is not None else None))


def _choice(seq):
    if len(seq) == 0:
        raise ValueError("cannot choose from empty sequence")
    return seq[_randint(0, len(seq))]


def _permutation(n):
    xp = backend.xp
    # returns list of python ints; may transfer from GPU, but that's fine for token ops
    p = xp.random.permutation(int(n))
    try:
        return [int(i) for i in p.tolist()]
    except Exception:
        # fallback: iterate
        return [int(p[i]) for i in range(int(n))]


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


def _one_hot_if_needed(y, num_classes=None, dtype=None):
    xp = backend.xp
    if dtype is None:
        dtype = backend.DTYPE
    y = xp.asarray(y)
    if y.ndim == 1:
        if num_classes is None:
            num_classes = int(y.max()) + 1
        oh = xp.eye(int(num_classes), dtype=dtype)[y.astype(xp.int64)]
        return oh
    return y.astype(dtype)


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