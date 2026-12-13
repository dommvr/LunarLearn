import lunarlearn.core.backend.backend as backend


class Stateful:
    """Base for Tensor, Parameter, Module, BaseLayer, optimizers, schedulers, and regularizers.

    Exposes device transfer, state and configuration hooks.
    """

    def to(self, device):
        """Move existing arrays and nested state to a device in place.

        Array shapes, dtypes and shared references are preserved. Lists, tuples
        and dictionary values are traversed. For tensors only data and gradients
        move, leaving the autograd graph alone.

        Lazy layers create weights on the current backend. Call `use_gpu()`
        before training on GPU and move the optimizer with `optimizer.to(device)`.

        Args:
            device (str): Destination 'cpu', 'gpu' or its alias 'cuda'.

        Returns:
            Stateful: This object with its state on the requested device.

        Raises:
            ValueError: If the device name is unsupported.
            ImportError: If GPU transfer requires a missing CuPy installation.
            RuntimeError: If CUDA cannot access the requested GPU.
        """
        device = backend.normalize_device(device)
        if device == "gpu":
            backend._require_gpu()
        return _move(self, device, {})

    def _device_fields(self):
        """Return the names of attributes that can contain device state."""
        return vars(self)

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg):
        return cls(**cfg)


def _move(value, device, memo):
    """Move each shared object once, recording mutable objects before descent."""
    key = id(value)
    if key in memo:
        return memo[key]

    if backend.is_array(value):
        memo[key] = backend.to_device(value, device)
        return memo[key]
    if isinstance(value, Stateful):
        memo[key] = value
        for name in value._device_fields():
            setattr(value, name, _move(getattr(value, name), device, memo))
    elif isinstance(value, list):
        memo[key] = value
        for i, item in enumerate(value):
            value[i] = _move(item, device, memo)
    elif isinstance(value, dict):
        memo[key] = value
        # Optimizer state uses parameter objects as keys.
        for name, item in value.items():
            value[name] = _move(item, device, memo)
    elif isinstance(value, tuple):
        items = [_move(item, device, memo) for item in value]
        items = type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        # A cycle through a mutable child may have rebuilt this tuple already.
        return memo.setdefault(key, items)
    return value
