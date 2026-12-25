import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.data.dataloader.datasets import IterableDataset
from lunarlearn.data.dataloader.utils import (_is_xp_array,
                                              _rebuild_sequence,
                                              _to_tensor_tree,
                                              compute_channel_mean_std,
                                              to_backend)
from lunarlearn.data.dataloader.collate import _collate



class DataLoader:
    """
    Unified mini-batch data loader supporting both map-style and iterable datasets,
    plus arbitrary sample structures via collate_fn.

    Parameters
    ----------
    dataset : Dataset or IterableDataset
        Source of individual samples.
    batch_size : int, default 32
        Positive number of samples per batch. Nonpositive values raise ValueError.
    shuffle : bool, default True
        Shuffle map-style indices once per epoch using the active backend.
    to_tensor : bool, default True
        Wrap collated arrays in tensors preserving their dtypes.
    collate_fn : callable, optional
        Combine a list of samples into a batch with leading batch axis. By default every field
        is stacked, also Tensors, and samples of different shapes stay in a list. Lists,
        tuples, namedtuples and dicts keep their structure.
    normalize : bool, default False
        Apply (x - mean) / (std + eps) to the input and return it in the backend dtype. The
        input is the first field of a tuple or list, normalize_key of a dict, or the whole
        sample if it is one array. Images of different sizes are normalized one by one.
        Normalized Tensors carry no gradient.
    stats_from : Dataset, optional
        Map-style source for missing statistics, defaulting to dataset.
    mean, std : array-like, optional
        Per-channel statistics of shape (C,). If either is missing, estimate both. They are
        required for a stream without stats_from, because it cannot be indexed.
    channel_dim : int, default 1
        Channel axis in the batch, e.g. 1 for (N, D) or (N, C, H, W), -1 for NHWC. Axis 0 of
        the batch holds the samples and raises ValueError.
    eps : float, default 1e-8
        Stabilizer added to the denominator.
    normalize_key : str, optional
        Input field to normalize in dictionary samples and batches. Required for them with
        normalize=True, and used also for the missing statistics.
    drop_last : bool, default False
        Omit the final incomplete batch from iteration and length.

    Raises
    ------
    ValueError
        For a nonpositive batch_size, channel_dim=0, a stream without statistics, or a
        dictionary without normalize_key.
    """
    def __init__(self,
                 dataset,
                 batch_size=32,
                 shuffle=True,
                 to_tensor=True,
                 collate_fn=None,
                 normalize=False,
                 stats_from=None,
                 mean=None,
                 std=None,
                 channel_dim=1,
                 eps=1e-8,
                 normalize_key=None,
                 drop_last=False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.to_tensor = to_tensor
        self.collate_fn = collate_fn if collate_fn is not None else _collate

        self.normalize = normalize
        self.mean, self.std = mean, std
        self.channel_dim = channel_dim
        self.eps = eps
        self.normalize_key = normalize_key
        self._gpu_statistics = {}  # name -> (dtype and GPU number, host values, GPU array)

        if normalize and channel_dim == 0:
            raise ValueError("channel_dim=0 selects the batch axis, choose a feature axis")

        if normalize and (mean is None or std is None):
            source = dataset if stats_from is None else stats_from
            if isinstance(source, IterableDataset):
                raise ValueError(
                    "normalize=True cannot compute statistics from a stream, because it has no "
                    "indices. Pass mean and std, or a map-style dataset as stats_from."
                )
            # Removing the leading batch axis leaves negative indices unchanged.
            sample_dim = channel_dim - 1 if channel_dim > 0 else channel_dim
            self.mean, self.std = compute_channel_mean_std(
                source, channel_dim=sample_dim, get_x=self._get_input
            )

        self.is_iterable = isinstance(dataset, IterableDataset)

        if not self.is_iterable:
            self.m = len(dataset)
            self.n_batches = self._batch_count(self.m)

    def _batch_count(self, size):
        full, remainder = divmod(size, self.batch_size)
        return full if self.drop_last or not remainder else full + 1

    def __len__(self):
        """Return the batch count, raising TypeError for an unsized stream."""
        return self._batch_count(len(self.dataset))

    def _get_indices(self):
        if not self.shuffle:
            return range(self.m)
        # Keep the backend RNG sequence but transfer all indices in one operation.
        return backend.to_device(backend.xp.random.permutation(self.m), "cpu")

    def _get_input(self, fields):
        """Return the field to normalize from one sample or from a collated batch."""
        if isinstance(fields, dict):
            if self.normalize_key not in fields:
                raise ValueError(
                    "normalize=True needs normalize_key to name the input field of a dictionary. "
                    f"Got normalize_key={self.normalize_key!r} and the fields {list(fields)}."
                )
            return fields[self.normalize_key]
        if isinstance(fields, (tuple, list)):
            return fields[0]
        return fields

    def _normalize_array(self, x, batched=True):
        """
        Return (x - mean) / (std + eps) on the device of x in the backend dtype.

        x is a batch (N, ...), or one sample without the batch axis if batched=False.
        """
        if isinstance(x, Tensor):
            return Tensor._from_result(self._normalize_array(x.data, batched))

        # Ignore non-array-ish stuff
        if not _is_xp_array(x):
            return x

        # channel_dim counts the batch axis, which a single sample does not have
        nd = x.ndim + (0 if batched else 1)
        cd = self.channel_dim if self.channel_dim >= 0 else nd + self.channel_dim
        if not 0 < cd < nd:
            raise ValueError(
                f"channel_dim={self.channel_dim} is not a feature axis of a batch with {nd} axes"
            )

        # Cast to float for sane normalization
        x = x.astype(backend.DTYPE, copy=False)

        # Broadcast mean/std along all dims except channel_dim
        shape = [1] * x.ndim
        shape[cd if batched else cd - 1] = -1
        mean = self._statistic("mean", x).reshape(shape)
        std = self._statistic("std", x).reshape(shape)

        return (x - mean) / (std + self.eps)

    def _statistic(self, name, x):
        """Return self.mean or self.std on the device of x in the backend dtype."""
        values = getattr(self, name)
        device = backend.device_of(x)
        if device == "cpu" or backend.device_of(values) == "gpu":
            return backend.to_device(values, device).astype(backend.DTYPE, copy=False)

        # A transfer to the GPU for every batch is slow, so keep the last array. The values are
        # compared on the host, because the user can also change them in place.
        values = np.array(values, dtype=backend.DTYPE)
        key = backend.DTYPE, backend._device_id(backend.get_array_module(x))
        old_key, old_values, array = self._gpu_statistics.get(name, (None, None, None))
        if old_key != key or not np.array_equal(old_values, values):
            array = backend.to_device(values, device)
            self._gpu_statistics[name] = key, values, array
        return array

    def _normalize_input(self, x, samples):
        """Normalize the input field x: one batch array, or a list with one array per sample."""
        if not isinstance(x, (tuple, list)):
            return self._normalize_array(x)
        # The default collate also returns a sequence if the input itself has fields. Each of
        # them is then a batch and not a sample, and the statistics cannot fit all of them.
        if self.collate_fn is _collate and isinstance(self._get_input(samples[0]), (tuple, list)):
            raise ValueError(
                "normalize=True needs one array per sample as the input, got a tuple or list. "
                "Convert a list of numbers to an array, or normalize several inputs in the dataset."
            )
        return _rebuild_sequence(x, [self._normalize_array(v, batched=False) for v in x])

    def _normalize_batch(self, out, samples):
        """
        Apply normalization to the "input" part of the batch.
        Common cases:
          - out is just x
          - out is (x, y)
          - out is dict with a known key (normalize_key)
        samples are the uncollated samples of the batch.
        """
        if not self.normalize or self.mean is None or self.std is None:
            return out

        if isinstance(out, dict):
            return {**out, self.normalize_key: self._normalize_input(self._get_input(out), samples)}

        # A list holds either the fields of the batch or images of different sizes. Only the
        # samples can tell: an array has no fields.
        images = isinstance(out, list) and any(isinstance(s, Tensor) or _is_xp_array(s) for s in samples)

        # tuple/list (assume first item is input)
        if isinstance(out, (tuple, list)) and len(out) >= 1 and not images:
            return _rebuild_sequence(out, [self._normalize_input(out[0], samples), *out[1:]])

        # single tensor/array, or a list of them
        return self._normalize_input(out, samples)

    def _make_batch(self, samples):
        """Collate samples, move them to the active device, then normalize and wrap them."""
        out = to_backend(self.collate_fn(samples))
        out = self._normalize_batch(out, samples)
        return _to_tensor_tree(out) if self.to_tensor else out

    def _read_batch(self, indices):
        """Return the batch of the samples at indices, a list of integers."""
        # Some datasets can take the whole batch at once, stacked like by the default collate.
        get_batch = getattr(self.dataset, "_get_batch", None) if self.collate_fn is _collate else None
        out = None if get_batch is None else get_batch(indices)
        if out is None:
            return self._make_batch([self.dataset[i] for i in indices])

        # Always a tuple (x, y) of arrays with a batch axis, so the samples are not needed.
        out = self._normalize_batch(to_backend(out), samples=())
        if not self.to_tensor:
            return out
        # The arrays are new, so the tensors take them without another copy.
        return tuple(v if isinstance(v, Tensor) else Tensor._from_result(v) for v in out)

    def __iter__(self):
        if self.is_iterable:
            batch = []
            for sample in self.dataset:
                batch.append(sample)
                if len(batch) == self.batch_size:
                    yield self._make_batch(batch)
                    batch = []
            if batch and not self.drop_last:
                yield self._make_batch(batch)

        else:
            indices = self._get_indices()
            for start in range(0, self.n_batches * self.batch_size, self.batch_size):
                end = min(start + self.batch_size, self.m)
                yield self._read_batch([int(i) for i in indices[start:end]])
