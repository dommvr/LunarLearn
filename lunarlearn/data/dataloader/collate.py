from itertools import chain

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp.amp import _suspend_casting
from lunarlearn.core import Tensor, ops
from lunarlearn.data.dataloader.utils import (_is_xp_array,
                                              _rebuild_sequence,
                                              _try_stack)



def _union_keys(batch):
    """Return the keys of all dicts: those of the first sample, then new ones as they appear."""
    # A dict keeps the order of insertion. The order of a set changes between Python runs.
    return list(dict.fromkeys(chain.from_iterable(batch)))


def _collate(batch):
    """
    Default collate function of DataLoader: one batch with the structure of the samples.

    The rule depends on all samples of a field, so their order does not matter:
      - None in any sample: keep list (optional fields)
      - dict: collate per key, a missing key counts as None. Keys keep the order of the first
        sample, new keys of later samples follow.
      - tuple/list: collate per field, a namedtuple keeps its type
      - strings: keep list
      - Tensor, NumPy or CuPy arrays: stack along a new batch axis (N, ...) on their device,
        keeping the dtype. Different shapes stay in a list.
      - scalars (python or np scalar): NumPy array (N,)
      - fallback, also for samples of different kinds: keep list

    Raises:
      ValueError: if tuples or lists of one field have different numbers of elements.
    """
    # A batch has only a few types, so checking them is faster than checking every sample.
    types = set(map(type, batch))
    # The most common field. The checks below would reach the same line only at the end.
    if types == {np.ndarray}:
        return _try_stack(batch)

    def every(*classes):
        # A plain loop, because a generator costs more than the check of one or two types.
        for t in types:
            if not issubclass(t, classes):
                return False
        return True

    if len(batch) == 0 or type(None) in types:
        return list(batch)

    # Dict samples
    if every(dict):
        return {k: _collate([b.get(k, None) for b in batch]) for k in _union_keys(batch)}

    # Tuple/list samples (zip fields)
    if every(tuple, list):
        sizes = list(map(len, batch))
        if len(set(sizes)) > 1:
            raise ValueError(
                f"Samples of one batch must have the same number of fields, got {sizes}. "
                "Convert lists of different lengths to arrays, or pass a collate_fn that pads them."
            )
        return _rebuild_sequence(batch[0], [_collate(list(f)) for f in zip(*batch, strict=True)])

    # Tensors -> one Tensor, or a list if the shapes differ
    if every(Tensor):
        if len({b.shape for b in batch}) > 1:
            return list(batch)
        # A batch keeps the dtype of the samples also inside autocast
        with _suspend_casting():
            return ops.stack(batch)

    # Strings, also NumPy ones, which are NumPy scalars as well
    if any(issubclass(t, str) for t in types):
        return list(batch)

    # Numeric scalars (python or numpy scalar) -> CPU vector
    if every(int, float, np.generic):
        return np.asarray(batch)

    # NumPy arrays, also together with scalars, or CuPy arrays -> stack if possible
    if every(int, float, np.generic, np.ndarray) or every(type(batch[0])) and _is_xp_array(batch[0]):
        return _try_stack(batch)

    # Fallback: keep list
    return list(batch)


def _stack_field(values):
    """
    Stack one field of the samples for the collate_* functions.

    Arrays, numbers and nested lists of one shape become a NumPy array (B, ...), those of
    different shapes a list of arrays. A field with a Tensor, a string or None in any sample
    stays a list of the original values.
    """
    if any(v is None or isinstance(v, (Tensor, str)) for v in values):
        return list(values)
    return _try_stack([np.asarray(v) for v in values])


def _host_array(value, dtype):
    """Return a Tensor, array or list as a NumPy array of the given dtype."""
    value = value.data if isinstance(value, Tensor) else value
    return backend.to_device(value, "cpu").astype(dtype, copy=False)


def collate_xy_stack(batch):
    """
    CPU-first (NumPy) collate for classic (x,y) datasets.
    Returns:
      X: np.ndarray stacked if possible else list
      Y: np.ndarray stacked if possible else list
    Then you run: batch = to_backend((X,Y), wrap_tensors=...)
    If tensors appear in x or y, both are returned as lists.
    """
    xs, ys = zip(*batch, strict=True)

    # If tensors slipped in, treat them as already-decided objects: keep list
    if any(isinstance(v, Tensor) for v in (*xs, *ys)):
        return list(xs), list(ys)

    return _stack_field(xs), _stack_field(ys)


def collate_detection(batch):
    """
    CPU-first detection collate.

    Expects samples dict with "image" (or "images"), "boxes": (K,4) and "labels": (K,).
    K can differ between samples. Boxes and labels can be lists, arrays or Tensors. An image
    without objects can have boxes=[], which gives boxes of shape (0,4).

    Returns:
      {
        "images": (B,C,H,W) np, or list for different sizes or Tensors,
        "targets": list of B dicts {"boxes": np.float32, "labels": np.int64, ...extra fields}
      }
    """
    if len(batch) == 0:
        return {"images": [], "targets": []}

    # accept either "image" or "images"
    key_img = "image" if ("image" in batch[0]) else "images"

    images = _stack_field([b[key_img] for b in batch])

    # Targets (ragged -> list of dicts)
    targets = []
    for b in batch:
        t = {
            "boxes": _host_array(b["boxes"], np.float32),
            "labels": _host_array(b["labels"], np.int64),
        }
        # An empty list has no second axis, but code that reads boxes[:, 0] needs it
        if t["boxes"].shape == (0,):
            t["boxes"] = t["boxes"].reshape(0, 4)
        # keep optional extra fields per target if present
        for k, v in b.items():
            if k not in (key_img, "boxes", "labels"):
                t[k] = v
        targets.append(t)

    return {"images": images, "targets": targets}


def collate_segmentation(batch, image_key="image", mask_key="mask"):
    """
    CPU-first segmentation collate.
    Returns:
      {"images": (B,C,H,W) np or list, "masks": (B,H,W) np or list}
    """
    if len(batch) == 0:
        return {"images": [], "masks": []}

    # Tensors and different sizes stay in lists
    images = _stack_field([b[image_key] for b in batch])
    masks = _stack_field([b[mask_key] for b in batch])

    return {"images": images, "masks": masks}


def collate_pad_tokens(batch, pad_id=0, label_key="label", ids_key="input_ids"):
    """
    CPU-first token padding collate.
    Returns:
      {
        "input_ids": (B,T) np.int64,
        "lengths": (B,) np.int64,
        "attention_mask": (B,T) np.int64,
        "labels": ... optional
      }

    Labels are returned if any sample has label_key. Integer labels become (B,) np.int64,
    floats keep their dtype, and label arrays are stacked to (B, ...). They stay a list if
    a sample has no label, a label is a Tensor or the shapes differ.
    """
    if len(batch) == 0:
        return {"input_ids": np.zeros((0, 0), dtype=np.int64),
                "lengths": np.zeros((0,), dtype=np.int64),
                "attention_mask": np.zeros((0, 0), dtype=np.int64)}

    # Gather ids as np.int64 vectors
    ids_list = []
    for b in batch:
        ids = b[ids_key]
        if isinstance(ids, Tensor):
            # keep tensor as-is: cannot safely pad without assuming tensor is CPU/contiguous
            # fallback: keep list of tensors
            ids_list.append(ids)
        else:
            arr = np.asarray(ids, dtype=np.int64).reshape(-1)
            ids_list.append(arr)

    # If token ids are tensors, return a safe ragged batch
    has_labels = label_key is not None and any(label_key in b for b in batch)
    if any(isinstance(ids, Tensor) for ids in ids_list):
        out = {"input_ids": ids_list}
        if has_labels:
            out["labels"] = [b.get(label_key, None) for b in batch]
        return out

    lengths = np.asarray([int(x.shape[0]) for x in ids_list], dtype=np.int64)
    T = int(lengths.max()) if lengths.size else 0

    X = np.full((len(batch), T), int(pad_id), dtype=np.int64)
    for i, ids in enumerate(ids_list):
        L = int(ids.shape[0])
        if L:
            X[i, :L] = ids

    attention_mask = np.zeros((len(batch), T), dtype=np.int64)
    for i, L in enumerate(lengths.tolist()):
        if L:
            attention_mask[i, :int(L)] = 1

    out = {"input_ids": X, "lengths": lengths, "attention_mask": attention_mask}

    # Optional labels
    if has_labels:
        labels = _stack_field([b.get(label_key, None) for b in batch])
        # Class numbers of any integer type become int64, one-hot vectors keep their dtype
        if isinstance(labels, np.ndarray) and labels.ndim == 1 and labels.dtype.kind in "biu":
            labels = labels.astype(np.int64)
        out["labels"] = labels

    return out


def collate_clip(batch, image_key="image"):
    """
    CPU-first CLIP-style collate.
    Returns:
      {"images": (B,C,H,W) np or list, "text": list[str]}  OR pos/neg lists.

    Each of "text", "text_pos" and "text_neg" is returned if any sample has it, with None for
    the samples without it. Raises KeyError if no sample has any of them.
    """
    if len(batch) == 0:
        return {"images": [], "text": []}

    images = _stack_field([b[image_key] for b in batch])

    out = {"images": images}

    for key in ("text", "text_pos", "text_neg"):
        if any(key in b for b in batch):
            out[key] = [b.get(key, None) for b in batch]

    if len(out) == 1:
        raise KeyError(f"No sample has 'text', 'text_pos' or 'text_neg', got the fields {_union_keys(batch)}")

    return out


def collate_pad_fields(batch, pad_id=0, keys=("input_ids",), return_mask=True):
    """
    CPU-first: pads multiple 1D token fields to max length in batch.
    Returns dict with padded fields, lengths, and optional attention_mask.

    Notes:
      - If a particular key is missing or None in any sample, that field is returned as a list.
      - If a particular key is a Tensor in any sample, that field is returned as a list (safe).
      - All padded fields are np.int64.
      - All other fields are returned as lists. "lengths" and "attention_mask" of the samples
        are replaced only if this function creates them: both need a padded field, and the
        mask also return_mask=True.
    """
    out = {}
    lengths_ref = None

    for key in keys:
        # gather sequences
        seqs = []
        missing = False

        for b in batch:
            v = b.get(key, None)
            if v is None:
                missing = True
                break
            if isinstance(v, Tensor):
                # safest: don't try to pad/stack tensors in CPU collate
                missing = True
                break
            seqs.append(np.asarray(v, dtype=np.int64).reshape(-1))

        if missing:
            out[key] = [b.get(key, None) for b in batch]
            continue

        lengths = np.asarray([int(s.shape[0]) for s in seqs], dtype=np.int64)
        T = int(lengths.max()) if lengths.size else 0

        X = np.full((len(batch), T), int(pad_id), dtype=np.int64)
        for i, s in enumerate(seqs):
            L = int(s.shape[0])
            if L:
                X[i, :L] = s

        out[key] = X

        # Use the first successfully padded key as the reference for lengths/mask
        if lengths_ref is None:
            lengths_ref = lengths
            if return_mask:
                mask = np.zeros((len(batch), T), dtype=np.int64)
                for i, L in enumerate(lengths.tolist()):
                    if L:
                        mask[i, :int(L)] = 1
                out["attention_mask"] = mask

    if lengths_ref is not None:
        out["lengths"] = lengths_ref

    # keep other non-token fields as lists (strings, metadata, etc.)
    # use union of keys to be robust
    for k in _union_keys(batch):
        if k in out:
            continue
        out[k] = [b.get(k, None) for b in batch]

    return out


def collate_lm_next_token(batch, ids_key="input_ids", labels_key="labels"):
    """
    CPU-first LM next-token collate.
    Expects each sample:
      {ids_key: (T,), labels_key: (T,)} as list/np arrays.
    Returns:
      {"input_ids": (B,T) np.int64, "labels": (B,T) np.int64}
    If tensors appear, returns lists (safe).
    """
    if len(batch) == 0:
        return {"input_ids": np.zeros((0, 0), dtype=np.int64),
                "labels": np.zeros((0, 0), dtype=np.int64)}

    if any(isinstance(b.get(key), Tensor) for b in batch for key in (ids_key, labels_key)):
        return {
            "input_ids": [b.get(ids_key, None) for b in batch],
            "labels": [b.get(labels_key, None) for b in batch],
        }

    xs = [np.asarray(b[ids_key], dtype=np.int64).reshape(-1) for b in batch]
    ys = [np.asarray(b[labels_key], dtype=np.int64).reshape(-1) for b in batch]

    return {"input_ids": _try_stack(xs), "labels": _try_stack(ys)}


def collate_seq2seq_pad(batch, pad_id=0, src_key="src", tgt_key="tgt"):
    """
    CPU-first seq2seq padding collate.

    Expects each sample dict:
      {src_key: 1D ids, tgt_key: 1D ids}

    Returns:
      {
        "src_ids": (B,Ts) np.int64,
        "src_lengths": (B,) np.int64,
        "tgt_ids": (B,Tt) np.int64,
        "tgt_lengths": (B,) np.int64,
        ...extra fields as lists
      }

    If tensors appear in src/tgt, returns lists for those fields (safe).
    """
    if len(batch) == 0:
        return {"src_ids": np.zeros((0, 0), dtype=np.int64),
                "src_lengths": np.zeros((0,), dtype=np.int64),
                "tgt_ids": np.zeros((0, 0), dtype=np.int64),
                "tgt_lengths": np.zeros((0,), dtype=np.int64)}

    # Detect tensor inputs
    if any(isinstance(b.get(key), Tensor) for b in batch for key in (src_key, tgt_key)):
        out = {
            "src_ids": [b.get(src_key, None) for b in batch],
            "tgt_ids": [b.get(tgt_key, None) for b in batch],
        }
        # keep extra fields
        for k in _union_keys(batch):
            if k in (src_key, tgt_key):
                continue
            out[k] = [b.get(k, None) for b in batch]
        return out

    srcs = [np.asarray(b[src_key], dtype=np.int64).reshape(-1) for b in batch]
    tgts = [np.asarray(b[tgt_key], dtype=np.int64).reshape(-1) for b in batch]

    src_len = np.asarray([int(s.shape[0]) for s in srcs], dtype=np.int64)
    tgt_len = np.asarray([int(t.shape[0]) for t in tgts], dtype=np.int64)

    Ts = int(src_len.max()) if src_len.size else 0
    Tt = int(tgt_len.max()) if tgt_len.size else 0

    src_ids = np.full((len(batch), Ts), int(pad_id), dtype=np.int64)
    tgt_ids = np.full((len(batch), Tt), int(pad_id), dtype=np.int64)

    for i, s in enumerate(srcs):
        L = int(s.shape[0])
        if L:
            src_ids[i, :L] = s
    for i, t in enumerate(tgts):
        L = int(t.shape[0])
        if L:
            tgt_ids[i, :L] = t

    out = {
        "src_ids": src_ids,
        "src_lengths": src_len,
        "tgt_ids": tgt_ids,
        "tgt_lengths": tgt_len,
    }

    # keep extra fields
    for k in _union_keys(batch):
        if k in (src_key, tgt_key):
            continue
        out[k] = [b.get(k, None) for b in batch]

    return out


def collate_video(batch, key="video"):
    """
    CPU-first video collate.
    Accepts either:
      - samples as np arrays (T,C,H,W) or list-like
      - samples as dicts with video at `key`

    Returns:
      - if dict samples: {"video": (B,T,C,H,W) np or list, ...other fields collated with _collate}
      - else: (B,T,C,H,W) np or list
    """
    if len(batch) == 0:
        return {"video": []} if isinstance(batch, list) else []

    if isinstance(batch[0], dict):
        out = {"video": _stack_field([b[key] for b in batch])}

        for k in _union_keys(batch):
            if k == key:
                continue
            out[k] = _collate([b.get(k, None) for b in batch])

        return out

    # non-dict samples
    return _stack_field(batch)


def collate_tracking(batch):
    """
    CPU-first tracking collate.

    Expects samples dict with:
      "video": (T,C,H,W)
      "boxes": (T,K,4)  (fixed K)
      "track_ids": (K,) or list length K
      optional "visible": (T,K)

    Returns:
      {
        "video": (B,T,C,H,W) np or list,
        "boxes": (B,T,K,4) np or list,
        "visible": (B,T,K) np or list (if any sample has it, None for the others),
        "track_ids": from first sample,
        ... extra fields collated
      }

    If tensors appear in video/boxes/visible, returns lists for those fields (safe).
    """
    if len(batch) == 0:
        return {"video": [], "boxes": [], "track_ids": None}

    # Tensors and different shapes stay in lists
    out = {
        "video": _stack_field([b["video"] for b in batch]),
        "boxes": _stack_field([b["boxes"] for b in batch]),
    }

    # A sample without the optional field gets None
    if any("visible" in b for b in batch):
        out["visible"] = _stack_field([b.get("visible", None) for b in batch])

    # Usually same for all samples; keep from first
    out["track_ids"] = batch[0].get("track_ids", None)

    # keep any extra metadata
    for k in _union_keys(batch):
        if k in ("video", "boxes", "visible", "track_ids"):
            continue
        out[k] = _collate([b.get(k, None) for b in batch])

    return out