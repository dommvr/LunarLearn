from contextlib import ExitStack, contextmanager
from functools import cache
from numbers import Real

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.normalization.spectralnorm import SpectralNorm

from .callback import Callback


def _blend(previous, current, decay, rest):
    # CuPy fuse can round scalar-only 1 - decay to float16, even for
    # float64 arrays. Pass the Python difference to keep both terms precise.
    return decay * previous + rest * current


@cache
def _gpu_blend():
    # Fuse both products and the sum into one launch per master weight.
    import cupy

    return cupy.fuse()(_blend)


def _arrays(model):
    modules = model.named_modules()
    weights, buffers = {}, {}
    for name, param, _ in model._named_parameter_members(include_non_trainable=True):
        weights[name] = param.data
        if isinstance(param.normalization, SpectralNorm):
            buffers[f"{name}.norm.u"] = param.normalization.u.data
    for path, module in modules:
        if isinstance(module, BaseLayer) and module._awaiting_initialization():
            raise RuntimeError(
                f"ModelEMA found an uninitialized layer at {path or '<root>'}. "
                "Run a forward pass that uses it, initialize it manually or remove it from the model."
            )
        for name, value in module._named_state_items():
            if backend.is_array(value):
                buffers[f"{path}.{name}" if path else name] = value
    if not weights:
        raise RuntimeError("ModelEMA needs initialized weights. Run one forward pass first.")
    return weights, buffers


def _copy(arrays):
    return {name: value.copy() for name, value in arrays.items()}


def _match(saved, current):
    if saved.keys() != current.keys():
        raise ValueError("ModelEMA names differ from the model. Use the same model structure.")
    for name, value in current.items():
        old = saved[name]
        if old.shape != value.shape:
            raise ValueError(f"ModelEMA expected {name} shape {old.shape}, got {value.shape}")
        device = backend.device_of(value)
        if backend.device_of(old) != device:
            old = backend.to_device(old, device)
        saved[name] = old.astype(value.dtype, copy=False)


class ModelEMA(Callback):
    """Track an exponential moving average of model weights after optimizer steps.

    The first update copies each unique master weight, including frozen ones.
    Later updates compute d * average + (1 - d) * weight elementwise for
    parameters of any shape. BatchNorm statistics and SpectralNorm vectors are
    copied at each update, as in PyTorch AveragedModel(use_buffers=False).

    The average remembers about 1 / (1 - d) steps, and after n steps the initial
    weights still have the share d**n. Choose d so that 1 / (1 - d) is at most
    about a tenth of the number of steps, for example 0.99 for 2000 steps. The
    default suits runs of at least 10 000 steps. A small GPT-2 trained for 2000
    steps reached a validation loss of 1.690 with the default average, which
    kept 0.999**2000 = 13.5% of the initial weights, and 1.561 without it.

    Validation scores drive schedulers, EarlyStopping and ModelCheckpoint.
    Epoch-end snapshots (including best weights) contain training weights.
    Ranger21(use_ema=True) maintains its own average independently. Avoid
    combining the two averages.

    Args:
        decay (float): Previous average coefficient d in [0, 1), default 0.999.
        use_for_eval (bool): Validate with averaged weights inside Trainer.train
            when an average exists, default True. Standalone evaluate is unchanged.

    Raises:
        ValueError: If decay is outside [0, 1).

    Example:
        Trainer snapshots omit callbacks. Save both at the same epoch boundary
        and restore them before continuing with a matching trainer::

            ema = ModelEMA()
            trainer.register_callbacks(ema)
            trainer.train(batches, epochs=5)
            lunarlearn.save(trainer, "train.npz")
            lunarlearn.save(ema, "ema.npz")

            trainer.load_state_dict(lunarlearn.load("train.npz"))
            ema = ModelEMA()
            ema.load_state_dict(lunarlearn.load("ema.npz"))
            trainer.register_callbacks(ema)
            trainer.train(batches, epochs=10)
    """

    def __init__(self, decay=0.999, use_for_eval=True):
        if not isinstance(decay, Real) or not 0 <= decay < 1:
            raise ValueError(f"decay must be in [0, 1), got {decay!r}")
        self.decay = float(decay)
        self.use_for_eval = use_for_eval
        self._weights = {}
        self._buffers = {}
        self._validation = ExitStack()

    def update(self, model):
        """Record one optimizer step from an initialized Module.

        Raises RuntimeError if any lazy layer is still uninitialized and
        ValueError if parameter or buffer names or shapes have changed.
        """
        weights, buffers = _arrays(model)
        if not self._weights:
            self._weights = _copy(weights)
        else:
            _match(self._weights, weights)
            _match(self._buffers, buffers)
            rest = 1 - self.decay
            for name, value in weights.items():
                average = self._weights[name]
                if backend.device_of(value) == "gpu":
                    self._weights[name] = _gpu_blend()(average, value, self.decay, rest)
                else:
                    # Reuse the private average for the first product and sum.
                    average *= self.decay
                    average += rest * value
        self._buffers = _copy(buffers)

    def _targets(self, model):
        weights, buffers = _arrays(model)
        if not self._weights:
            raise RuntimeError("ModelEMA has no weights. Call update(model) first.")
        _match(self._weights, weights)
        _match(self._buffers, buffers)
        return [(value, saved[name]) for current, saved in ((weights, self._weights), (buffers, self._buffers))
                for name, value in current.items()]

    def copy_to(self, model):
        """Overwrite a matching Module's weights and buffers in place.

        Raises RuntimeError for uninitialized weights and ValueError for
        incompatible names or shapes.
        """
        for value, average in self._targets(model):
            value[...] = average

    @contextmanager
    def average_weights(self, model):
        """Yield the Module with averages installed and restore it even on error.

        Do not move the model with to() inside the block. Restoration writes
        to the original arrays, which a device transfer can replace.

        Use with ema.average_weights(model) for sampling. Raises RuntimeError
        before initialization or update and ValueError for a mismatched model.
        """
        targets = self._targets(model)
        original = [(value, value.copy()) for value, _ in targets]
        try:
            for value, average in targets:
                value[...] = average
            yield model
        finally:
            for value, saved in original:
                value[...] = saved

    def on_train_start(self, trainer, **logs):
        """Start counting from the trainer's current or restored step."""
        self._last_step = trainer.trained_steps

    def _after_step(self, trainer):
        if trainer.trained_steps != self._last_step:
            self.update(trainer.model)
            self._last_step = trainer.trained_steps

    def on_batch_end(self, trainer, **logs):
        """Ignore accumulation batches and rejected gradient groups."""
        self._after_step(trainer)

    def on_validation_start(self, trainer, **logs):
        """Include a short final group stepped after the last batch event."""
        self._after_step(trainer)
        if self.use_for_eval and self._weights:
            self._validation.enter_context(self.average_weights(trainer.model))

    def on_validation_end(self, trainer, **logs):
        """Restore training weights before epoch-end snapshots."""
        self._validation.close()

    def on_epoch_end(self, trainer, **logs):
        """Include a short final group even without validation."""
        self._after_step(trainer)

    def state_dict(self):
        """Return independent settings, averaged weights and latest buffers."""
        return dict(decay=self.decay, use_for_eval=self.use_for_eval,
                    weights=_copy(self._weights), buffers=_copy(self._buffers))

    def load_state_dict(self, state):
        """Restore a state_dict snapshot. Arrays follow the model on next use.

        Raises ValueError for invalid decay and KeyError for missing fields.
        """
        restored = ModelEMA(state["decay"], state["use_for_eval"])
        weights, buffers = _copy(state["weights"]), _copy(state["buffers"])
        self.decay, self.use_for_eval = restored.decay, restored.use_for_eval
        self._weights, self._buffers = weights, buffers
