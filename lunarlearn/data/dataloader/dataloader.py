import lunarlearn.core.backend.backend as backend
from lunarlearn.data.dataloader.datasets import IterableDataset
from lunarlearn.data.dataloader.utils import _to_tensor_tree, compute_channel_mean_std, to_backend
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
        Combine a list of samples into a batch with leading batch axis.
    normalize : bool, default False
        Apply (x - mean) / (std + eps) to input features and return them in the backend dtype.
    stats_from : Dataset, optional
        Map-style source for missing statistics, defaulting to dataset.
    mean, std : array-like, optional
        Per-channel statistics of shape (C,). If either is missing, estimate both.
    channel_dim : int, default 1
        Channel axis in the batch, e.g. 1 for (N, D) or (N, C, H, W), -1 for NHWC.
    eps : float, default 1e-8
        Stabilizer added to the denominator.
    normalize_key : str, optional
        Input field to normalize in dictionary batches.
    drop_last : bool, default False
        Omit the final incomplete batch from iteration and length.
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

        if normalize and (mean is None or std is None):
            source = dataset if stats_from is None else stats_from
            # Removing the leading batch axis leaves negative indices unchanged.
            if channel_dim == 0:
                raise ValueError("channel_dim=0 selects the batch axis, choose a feature axis")
            sample_dim = channel_dim - 1 if channel_dim > 0 else channel_dim
            self.mean, self.std = compute_channel_mean_std(source, channel_dim=sample_dim)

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

    def _normalize_array(self, x):
        """Return (x - mean) / (std + eps) on the active device in the backend dtype."""
        xp = backend.xp
        # Only normalize if requested
        if self.mean is None or self.std is None:
            return x

        # Ignore non-array-ish stuff
        if not hasattr(x, "shape"):
            return x

        # Cast to float for sane normalization
        x = x.astype(backend.DTYPE, copy=False)

        mean = xp.asarray(self.mean, dtype=backend.DTYPE)
        std = xp.asarray(self.std, dtype=backend.DTYPE)

        # Broadcast mean/std along all dims except channel_dim
        nd = x.ndim
        cd = self.channel_dim if self.channel_dim >= 0 else (nd + self.channel_dim)
        shape = [1] * nd
        shape[cd] = mean.size

        mean = mean.reshape(shape)
        std = std.reshape(shape)

        return (x - mean) / (std + self.eps)

    def _normalize_batch(self, out):
        """
        Apply normalization to the "input" part of the batch.
        Common cases:
          - out is just x
          - out is (x, y)
          - out is dict with a known key (normalize_key)
        """
        if not self.normalize:
            return out
        
        if self.mean is None or self.std is None:
            return out

        # dict-like
        if self.normalize_key is not None and isinstance(out, dict) and self.normalize_key in out:
            out = dict(out)
            out[self.normalize_key] = self._normalize_array(out[self.normalize_key])
            return out

        # tuple/list (assume first item is input)
        if isinstance(out, (tuple, list)) and len(out) >= 1:
            x0 = self._normalize_array(out[0])
            if isinstance(out, tuple):
                return (x0, *out[1:])
            out = list(out)
            out[0] = x0
            return out

        # single tensor/array
        return self._normalize_array(out)

    def __iter__(self):
        if self.is_iterable:
            batch = []
            for sample in self.dataset:
                batch.append(sample)
                if len(batch) == self.batch_size:
                    out = self.collate_fn(batch)
                    out = to_backend(out)
                    out = self._normalize_batch(out)
                    if self.to_tensor:
                        out = _to_tensor_tree(out)
                    yield out
                    batch = []
            if batch and not self.drop_last:
                out = self.collate_fn(batch)
                out = to_backend(out)
                out = self._normalize_batch(out)
                if self.to_tensor:
                    out = _to_tensor_tree(out)
                yield out

        else:
            indices = self._get_indices()
            for start in range(0, self.n_batches * self.batch_size, self.batch_size):
                end = min(start + self.batch_size, self.m)
                batch_idx = indices[start:end]

                batch = [self.dataset[int(i)] for i in batch_idx]

                out = self.collate_fn(batch)
                out = to_backend(out)
                out = self._normalize_batch(out)
                if self.to_tensor:
                    out = _to_tensor_tree(out)
                yield out