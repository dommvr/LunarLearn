import operator

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor



def _is_np_array(x):
    return isinstance(x, np.ndarray)


def _is_np_scalar(x):
    return isinstance(x, (np.generic,))


def _is_xp_array(x):
    return isinstance(x, np.ndarray) or (cp is not None and isinstance(x, cp.ndarray))


def _count_axes(value):
    """
    Return the number of axes of an array, a Tensor or a nested list of numbers, else None.

    A list of arrays gives the axes of its first array, because it holds several inputs.
    """
    depth = 0
    while isinstance(value, (tuple, list)) and value:
        value, depth = value[0], depth + 1
    if isinstance(value, Tensor) or _is_xp_array(value):
        return value.ndim
    return depth if isinstance(value, (int, float, np.number, np.bool_)) else None


def _try_stack(arrays):
    """
    Stack arrays or numbers of one shape along a new batch axis, on their device.

    Different shapes, e.g. images of different sizes, are returned as a list. The shapes are
    compared first, so any other error of stack reaches the user.
    """
    # Python numbers have no shape. np.shape would convert every value, which is slow.
    if len({getattr(a, "shape", ()) for a in arrays}) > 1:
        return list(arrays)
    # CuPy arrays come only with other CuPy arrays, so the first element tells the module.
    xp = backend.get_array_module(arrays[0]) if _is_xp_array(arrays[0]) else np
    return xp.stack(arrays, axis=0)


def _take_rows(columns, indices):
    """
    Return the rows at indices of every column as new arrays (N, ...).

    None means that a column is not a NumPy array of numbers in the native byte order. Only
    for such arrays the rows equal the default collate of the single samples: it keeps strings
    in a list, changes the byte order and can treat other array types differently.
    """
    for column in columns:
        if type(column) not in (np.ndarray, np.memmap):
            return None
        if column.dtype.kind not in "biufc" or not column.dtype.isnative:
            return None
    # One indexing copies all rows in C instead of one Python call per sample.
    return [column[indices] for column in columns]


def _rebuild_sequence(original, items):
    """Return items in a list or tuple of the same type as original, also in a namedtuple."""
    cls = type(original)
    # A namedtuple takes its fields as separate arguments, other sequences take one iterable.
    return cls(*items) if hasattr(cls, "_fields") else cls(items)


def _to_tensor_tree(obj):
    """
    Recursively convert arrays and NumPy numbers to tensors without changing their dtypes.

    Strings, Python numbers and other objects stay as they are. Lists, e.g. of arrays with
    different shapes, stay lists.
    """
    if isinstance(obj, Tensor):
        return obj
    if isinstance(obj, dict):
        return {k: _to_tensor_tree(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return _rebuild_sequence(obj, [_to_tensor_tree(v) for v in obj])
    if isinstance(obj, str):
        return obj
    # Indexing a 1D array gives a NumPy scalar, e.g. the label of one sample.
    if _is_xp_array(obj) or isinstance(obj, (np.number, np.bool_)):
        return Tensor(obj, dtype=obj.dtype, requires_grad=False)
    return obj


def _check_equal_lengths(lengths):
    """
    Raise ValueError unless all inputs of a dataset have the same number of samples.

    lengths maps the name of every input to its length, and the message lists all of them.
    """
    if len(set(lengths.values())) > 1:
        sizes = ", ".join(f"{name} has {length}" for name, length in lengths.items())
        raise ValueError(f"All inputs must have the same length, but {sizes}.")


def _sample_index(idx, length):
    """
    Return idx as an integer in [0, length), counting a negative one from the end.

    The IndexError for other values also ends `for sample in dataset`, because Python calls
    __getitem__ with 0, 1, 2, ... until it raises this error.
    """
    i = operator.index(idx)
    if not -length <= i < length:
        raise IndexError(f"Index {i} is out of range for a dataset with {length} samples.")
    return i + length if i < 0 else i


def _one_hot(label, num_classes, dtype):
    """
    Return a vector of shape (num_classes,) with 1 at position label and 0 elsewhere.

    Raises:
        ValueError: if label is outside [0, num_classes). NumPy would accept -1 and select
            the last class.
    """
    label, num_classes = int(label), int(num_classes)
    if not 0 <= label < num_classes:
        raise ValueError(
            f"A one-hot label must be in the range [0, {num_classes}), got {label}. "
            "Correct the label or set num_classes."
        )
    out = np.zeros((num_classes,), dtype=dtype)
    out[label] = 1
    return out


def _window_starts(length, block_size, stride, next_token):
    """
    Return the starts of all full windows in a stream of tokens and the tokens a window needs.

    With next_token=True a window needs block_size + 1 tokens, because the labels are the
    inputs shifted by one position.

    Raises:
        ValueError: if block_size or stride is not positive.
    """
    for name, value in (("block_size", block_size), ("stride", stride)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    need = block_size + (1 if next_token else 0)
    return list(range(0, length - need + 1, stride)), need


def _check_columns(path, present, required):
    """Raise ValueError unless a CSV file has all required columns. present can be None."""
    present = list(present or [])
    missing = [name for name in required if name not in present]
    if missing:
        raise ValueError(f"Missing columns {missing} in {str(path)!r}. The file has the columns {present}.")


def _read_text_file(path, encoding="utf-8"):
    with open(path, "r", encoding=encoding) as f:
        return f.read()


def _tokenize_text(text, tokenizer):
    """
    tokenizer can return:
      - list[int]
      - xp array
      - numpy array
    """
    out = tokenizer.encode(text)
    return np.asarray(out, dtype=np.int64)


def _pad_1d(ids, max_len, pad_id=0, truncate=True):
    """
    Pad token ids of shape (L,) to max_len, or cut them if truncate=True.

    Returns:
        (padded_ids, attention_mask, length): int64 arrays of shapes (max_len,), (max_len,)
        and (). The mask is 1 for tokens and 0 for padding.

    Raises:
        ValueError: if the sequence is longer than max_len and truncate=False.
    """
    if not _is_xp_array(ids):
        ids = np.asarray(ids, dtype=np.int64)
    ids = ids.astype(np.int64)

    L = int(ids.shape[0])
    if L > max_len:
        if not truncate:
            raise ValueError(
                f"A sequence of {L} tokens is longer than max_len={max_len}. "
                "Increase max_len or set truncate=True."
            )
        ids = ids[:max_len]
        L = max_len

    out = np.full((max_len,), int(pad_id), dtype=np.int64)
    out[:L] = ids
    mask = np.zeros((max_len,), dtype=np.int64)
    mask[:L] = 1
    return out, mask, np.asarray(L, dtype=np.int64)


def _random_generator(random_state):
    """
    Return the NumPy generator that draws a split, also when the active backend is GPU.

    An integer seeds a new local generator, so splitting the data does not change later draws
    of weights, dropout or batch order. None selects the global generator, which
    backend.set_seed controls. The same seed gives the same split on CPU and GPU.
    """
    return np.random if random_state is None else np.random.RandomState(int(random_state))


def split_dataset_by_indices(dataset, train_idx, test_idx):
    """
    Return the training and the test part of a map-style dataset as SubsetDatasets.

    The indices are 1D NumPy arrays or sequences of integers, e.g. one split from
    train_test_split_indices or KFold.
    """
    # Import here because the datasets module imports these utilities.
    from lunarlearn.data.dataloader.datasets import SubsetDataset

    return SubsetDataset(dataset, train_idx), SubsetDataset(dataset, test_idx)


def random_split(dataset, lengths, random_state=None):
    """
    Split a dataset at random into multiple SubsetDatasets with given lengths.
    Example: train,val = random_split(ds, [5000, 1000], random_state=123)

    Args:
      dataset: map-style dataset with __len__ and __getitem__.
      lengths: nonnegative integers that sum to len(dataset).
      random_state: optional seed of a local generator, which leaves the global one unchanged.
                    If None, draws from the global NumPy generator.

    Returns:
      list of SubsetDataset, one per length. Every sample belongs to exactly one of them.

    Raises:
      ValueError: if a length is negative or not an integer, or the sum differs from len(dataset).
    """
    # Import here because the datasets module imports these utilities.
    from lunarlearn.data.dataloader.datasets import SubsetDataset

    n = len(dataset)
    lengths = list(lengths)
    if sum(lengths) != n or any(L < 0 or int(L) != L for L in lengths):
        raise ValueError(
            f"lengths must be nonnegative integers that sum to len(dataset)={n}, got {lengths}"
        )

    perm = _random_generator(random_state).permutation(n).tolist()
    out = []
    start = 0
    for L in lengths:
        out.append(SubsetDataset(dataset, perm[start:start + int(L)]))
        start += int(L)
    return out


@np.errstate(invalid="ignore", over="ignore")
def _channel_moments(x, channel_axis):
    """
    Return the mean and the sum of squared deviations of every channel of one sample.

    Both are computed in float64 on the device of x and returned as NumPy arrays of shape (C,).
    NaN or infinity in x makes the second one NaN.
    """
    xp = backend.get_array_module(x)
    C = x.shape[channel_axis]
    # astype copies, so the subtraction below does not change the data of the user.
    x = x.astype(xp.float64)
    # Channel axis first, then one row per channel. The order of the pixels does not matter.
    x = x.swapaxes(0, channel_axis).reshape(C, -1)  # (C, pixels)
    mean = x.sum(axis=1, keepdims=True) / x.shape[1]
    x -= mean
    squares = (x * x).sum(axis=1)
    return backend.to_device(mean[:, 0], "cpu"), backend.to_device(squares, "cpu")


def compute_channel_mean_std(
    dataset,
    channel_dim=0,
    eps=1e-8,
    max_samples=None,
    get_x=None,
):
    """
    Compute per-channel mean/std over a map-style dataset by iterating dataset[i].

    Every pixel has the same weight, also when the samples have different sizes. For the n
    pixels of a channel, mean = sum(x) / n and std = sqrt(sum((x - mean)^2) / n + eps).

    The statistics of the samples are merged one by one in float64. For two groups with sizes
    n1 and n2, means m1 and m2 and sums of squared deviations M1 and M2, and d = m2 - m1:

        n = n1 + n2,   m = m1 + d * n2 / n,   M = M1 + M2 + d^2 * n1 * n2 / n

    The shorter formula E[x^2] - E[x]^2 subtracts two almost equal numbers when the mean is
    large compared with the deviation, and loses the variance to rounding.

    Assumptions:
      - Each sample is a feature vector (D,) or an array such as (C,H,W) or (H,W,C).
      - You choose channel_dim relative to the SAMPLE (not batched) array.
        Examples:
          channel-first sample: (C,H,W) -> channel_dim=0
          channel-last  sample: (H,W,C) -> channel_dim=-1

    Args:
      dataset: supports __len__ and __getitem__. Samples can be NumPy or CuPy arrays or Tensors
               of any numeric dtype. Statistics of a CuPy sample are computed on GPU.
      channel_dim: channel axis in the sample x.
      eps: added to the variance for numerical stability. Lower it if the variance of the data
           is not much larger than 1e-8.
      max_samples: optional cap for faster estimation (uses first N samples).
      get_x: optional function(sample)->x to extract x from arbitrary structures.
             If None, tries: dict["x"], tuple/list[0], else sample itself.

    Returns:
      mean: array of shape (C,)
      std:  array of shape (C,)
      Both are on the active device in the backend dtype.

    Raises:
      ValueError: if there are no samples or no pixels, a sample contains NaN or infinity,
                  channel_dim is out of range, or the number of channels changes.
    """
    m = len(dataset)
    if max_samples is not None:
        m = min(m, int(max_samples))

    mean = None      # running mean of every channel, float64 on the CPU
    squares = None   # running sum of squared deviations from the mean
    n_total = 0      # total number of pixels per channel accumulated

    def _default_get_x(sample):
        if isinstance(sample, dict):
            if "x" in sample:
                return sample["x"]
            # fall back to first value if you insist on chaos
            return next(iter(sample.values()))
        if isinstance(sample, (tuple, list)):
            return sample[0]
        return sample

    extractor = get_x if get_x is not None else _default_get_x

    for i in range(m):
        x = extractor(dataset[i])
        if isinstance(x, Tensor):
            x = x.data
        if not _is_xp_array(x):
            x = np.asarray(x)

        if x.ndim < 1:
            raise ValueError(f"Expected at least one feature axis, got shape {x.shape} at index {i}")

        cd = channel_dim if channel_dim >= 0 else (x.ndim + channel_dim)
        if cd < 0 or cd >= x.ndim:
            raise ValueError(f"channel_dim={channel_dim} invalid for sample shape {x.shape} at index {i}")

        C = x.shape[cd]
        if mean is None:
            mean, squares = np.zeros(C), np.zeros(C)

        # Safety: ensure consistent channel count across samples
        if C != mean.shape[0]:
            raise ValueError(
                f"Inconsistent channel count: expected {mean.shape[0]}, got {C} "
                f"for sample shape {x.shape} at index {i}"
            )
        if x.size == 0:
            continue

        # Pixels per channel in this sample. A feature vector has one value per channel.
        count = x.size // C
        x_mean, x_squares = _channel_moments(x, cd)
        if not np.isfinite(x_squares).all():
            raise ValueError(
                f"Sample {i} contains NaN, infinity or values whose squares overflow float64. "
                "Clean or rescale the data before computing its statistics."
            )

        delta = x_mean - mean
        n_new = n_total + count
        mean += delta * (count / n_new)
        squares += x_squares + delta * delta * (n_total * count / n_new)
        n_total = n_new

    if n_total == 0:
        raise ValueError(f"Cannot compute statistics from {m} samples without any values.")

    std = np.sqrt(squares / n_total + eps)
    xp = backend.xp
    return xp.asarray(mean, dtype=backend.DTYPE), xp.asarray(std, dtype=backend.DTYPE)


def to_backend(batch, *, dtype=None, wrap_tensors=False):
    """
    Recursively move a collated CPU batch (NumPy / Python structures) to the current backend xp.

    Rules:
      - NumPy or CuPy array -> current device, preserving dtype unless overridden
      - python scalars / np scalars -> xp.asarray (vector/scalar)
      - dict/list/tuple -> recurse, a namedtuple keeps its type
      - str -> keep as-is
      - None -> keep as-is
      - Tensor -> leave as-is by default

    Args:
      dtype: if not None, casts numeric arrays to this dtype on backend.
             (Use carefully: token ids should stay int64.)
      wrap_tensors: if True, wrap xp arrays into Tensor(requires_grad=False) recursively.
    """
    xp = backend.xp
    # None
    if batch is None:
        return None

    # Strings
    if isinstance(batch, str):
        return batch

    # Tensor: keep as-is (assume user knows what they did)
    if isinstance(batch, Tensor):
        return batch

    if backend.is_array(batch):
        out = backend.to_device(batch, backend.get_device())
        if dtype is not None:
            out = out.astype(dtype, copy=False)
        if wrap_tensors:
            out = Tensor(out, dtype=out.dtype, requires_grad=False)
        return out

    # dict
    if isinstance(batch, dict):
        return {k: to_backend(v, dtype=dtype, wrap_tensors=wrap_tensors) for k, v in batch.items()}

    # list/tuple
    if isinstance(batch, (list, tuple)):
        converted = [to_backend(v, dtype=dtype, wrap_tensors=wrap_tensors) for v in batch]
        return _rebuild_sequence(batch, converted)

    # numpy scalar / python scalar
    if isinstance(batch, (int, float, bool)) or _is_np_scalar(batch):
        out = xp.asarray(batch, dtype=(dtype if dtype is not None else None))
        if wrap_tensors:
            out = Tensor(out, dtype=out.dtype, requires_grad=False)
        return out

    # Fallback: keep as-is
    return batch