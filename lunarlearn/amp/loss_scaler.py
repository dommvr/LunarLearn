import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor


def _parameters_with_grad(model, *, include_frozen=False):
    """Match the optimizer's freeze rules unless unscaling all gradients."""
    for entry in model.parameters(with_layer=True):
        if isinstance(entry, dict):
            param, layer = entry["param"], entry.get("layer")
        else:
            param, layer = entry, None
        if getattr(param, "grad", None) is None:
            continue
        if include_frozen or not (getattr(param, "frozen", False) or getattr(layer, "frozen", False)):
            yield param


def _read_scalars(values):
    """Copy 0-d arrays to the host with one transfer per device.

    CuPy starts kernels without waiting for their results. Reading a value, also
    through bool(x) or float(x), makes the host wait until the GPU has finished
    all earlier work, and then the GPU waits for new kernels. One read per
    parameter therefore stops the training step once per parameter. Stacking
    the results on the device first leaves a single wait, however many there are.

    Args:
        values (list): Scalar NumPy or CuPy arrays. Values on one device share a dtype.

    Returns:
        list: Python numbers in the order of `values`.
    """
    result = [None] * len(values)
    for device in ("cpu", "gpu"):
        index = [i for i, value in enumerate(values) if backend.device_of(value) == device]
        if not index:
            continue
        # NumPy reductions return scalars rather than arrays, so only CuPy values name their module.
        xp = np if device == "cpu" else backend.get_array_module(values[index[0]])
        numbers = backend.to_device(xp.stack([values[i] for i in index]), "cpu").tolist()
        for i, number in zip(index, numbers, strict=True):
            result[i] = number
    return result


def _finite_flags(gradients):
    """Reduce each gradient on its own device before copying any results."""
    return [backend.get_array_module(g).isfinite(g).all() for g in gradients]


def _all_finite(gradients):
    """Return whether all arrays are free of NaN and infinity, with one read per device.

    A sum can overflow even when every individual gradient is finite, so the
    elements are tested before the reduction.
    """
    return all(_read_scalars(_finite_flags(gradients)))


class BaseLossScaler:
    """
    Base class for loss scaling in mixed-precision training.

    Loss scaling helps prevent underflow in float16 computations by multiplying
    the loss by a large scale factor before backpropagation, then dividing gradients
    by the same factor before the optimizer step.

    This class provides core gradient handling utilities used by static and dynamic
    scalers.
    """
    def __init__(self):
        self.scale = None

    def get_config(self):
        """Return the scaler configuration without pending gradient checks."""
        from lunarlearn.utils.serialization import serialize_value

        init_params = ["init_scale", "scale_factor", "min_scale", "max_scale", "step"]

        return {
            "module": self.__class__.__module__,
            "class": self.__class__.__name__,
            "params": {
                k: serialize_value(v)
                for k, v in self.__dict__.items()
                if k in init_params
            },
            "extra": {
                k: serialize_value(v)
                for k, v in self.__dict__.items()
                if k not in init_params and k not in ("layers", "_found_inf", "_penalty_finite", "_penalty_overflow")
            }
        }

    @classmethod
    def from_config(cls, config):
        """Build a scaler from a configuration dictionary returned by `get_config`."""
        import importlib

        # Import the module and class
        module = importlib.import_module(config["module"])
        klass = getattr(module, config["class"])

        # Initialize object with params
        obj = klass(**config.get("params", {}))

        # Set extra attributes after init
        for k, v in config.get("extra", {}).items():
            setattr(obj, k, v)

        return obj

    def scale_loss(self, loss: Tensor) -> Tensor:
        """Multiply the loss by the scale without rounding the factor to float16.

        Args:
            loss (Tensor): Scalar floating-point loss.

        Returns:
            Tensor: Scaled scalar in at least master precision for half inputs.
            Backward multiplies the incoming gradient by the same factor.
        """
        # Import here because amp.amp constructs the dynamic scaler.
        from lunarlearn.amp.amp import _cast_arg_to, _suspend_casting

        with _suspend_casting():
            if loss.dtype == backend.C_DTYPE:
                loss = _cast_arg_to(loss, backend.DTYPE, {})
            return loss * self.scale

    def _iter_grads(self, model, *, include_frozen=False):
        """Yield each gradient array once, even for shared parameters."""
        seen = set()
        for p in _parameters_with_grad(model, include_frozen=include_frozen):
            grad = p.grad
            if id(grad) not in seen:
                seen.add(id(grad))
                yield grad

    def check_if_safe(self, model) -> bool:
        """Return True if all gradients of unfrozen parameters are finite.

        Args:
            model (Module): Model whose parameters hold NumPy or CuPy gradients.
        """
        return _all_finite(self._iter_grads(model))
    
    def unscale_grads(self, model) -> bool:
        """Divide all gradients, including frozen ones, by the scale on a safe step.

        Args:
            model (Module): Model with gradients of the scaled loss.

        Returns:
            bool: True if safe to step. Non-finite gradients on unfrozen parameters
            leave all arrays unchanged and return False.
        """
        if not self.check_if_safe(model):
            return False
        for grad in self._iter_grads(model, include_frozen=True):
            grad /= self.scale
        return True

    def update(self):
        """Finish a group of optimizer steps, keeping a fixed scale unchanged."""


class StaticLossScaler(BaseLossScaler):
    """
    Static loss scaler for mixed-precision training.

    Uses a fixed scaling factor throughout training. This is simpler and slightly
    faster than dynamic scaling, but may not adapt well if gradient magnitudes vary
    significantly during training.

    Args:
        scale (float): Fixed loss multiplier. Defaults to 1024.
    """
    def __init__(self, scale=1024):
        super().__init__()
        self.scale = scale


class DynamicLossScaler(BaseLossScaler):
    """
    Dynamic loss scaler for mixed-precision training.

    Call `scale_loss(loss).backward()` for each loss and `unscale_grads(model)`
    before each optimizer step. Step only when it returns True. Call `update()`
    once after all models, even when some steps were skipped. Any non-finite
    gradient reduces the next scale. Consecutive finite updates increase it.

    This approach is more robust than static scaling and recommended in most cases.

    Args:
        init_scale (float): Initial loss multiplier. Defaults to 1024.
        scale_factor (float): Growth multiplier and backoff divisor. Defaults to 2.
        min_scale (float): Lower limit after backoff. Defaults to 1.
        max_scale (float): Upper limit after growth. Defaults to 65536.
        step (int): Number of consecutive finite steps per increase. Defaults to 5.
    """
    def __init__(self, init_scale=1024, scale_factor=2, min_scale=1, max_scale=2**16, step=5):
        self.scale = float(init_scale)
        self.temp_scale = self.scale
        self.scale_factor = float(scale_factor)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.step = step
        self.good_steps = 0
        # None means no model has been checked since the last update.
        self._found_inf: bool | None = None
        # A penalty has no model identity. Its overflow blocks all pending
        # steps, whereas a bad weight gradient only blocks its own model.
        self._penalty_finite = {}
        self._penalty_overflow = False

    def state_dict(self):
        """Return a snapshot of the scale, growth progress and scaling policy.

        Returns:
            dict: Scalar values sufficient to resume after `update()`.
            Pending gradient checks are local to the current group of steps.
        """
        return {
            "scale": self.scale,
            "temp_scale": self.temp_scale,
            "scale_factor": self.scale_factor,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "step": self.step,
            "good_steps": self.good_steps,
        }

    def load_state_dict(self, state):
        """Restore the scale, growth progress and scaling policy in place.

        Args:
            state (dict): Snapshot from `state_dict()`.

        Raises:
            KeyError: If a required field is missing.
        """
        values = {key: state[key] for key in self.state_dict()}
        for key, value in values.items():
            setattr(self, key, value)
        self._found_inf = None
        self._penalty_finite.clear()
        self._penalty_overflow = False

    def _record_penalty(self, grad):
        """Accumulate one 0-D flag per device without synchronizing with the host."""
        device = backend.device_of(grad)
        xp = backend.get_array_module(grad)
        finite = xp.isfinite(grad).all()
        if device in self._penalty_finite:
            self._penalty_finite[device] &= finite
        else:
            self._penalty_finite[device] = xp.asarray(finite)

    def _check_finite(self, gradients=()):
        """Read pending penalty flags together with the current model's checks."""
        if self._penalty_overflow:
            return False
        count = len(self._penalty_finite)
        checks = [*self._penalty_finite.values(), *_finite_flags(gradients)]
        if not checks:
            return True
        values = _read_scalars(checks)
        self._penalty_finite.clear()
        self._penalty_overflow = not all(values[:count])
        return all(values)

    def check_if_safe(self, model) -> bool:
        """Check the model's trainable gradients and any shared penalty gradients.

        Args:
            model (Module): Model whose parameters hold the scaled gradients.

        Returns:
            bool: True if both checks pass. A failed penalty check persists until update().
        """
        return self._check_finite(self._iter_grads(model))

    def unscale_grads(self, model) -> bool:
        """Unscale this model and record its finiteness for the next `update()`.

        Args:
            model (Module): Model with gradients of the scaled loss.

        Returns:
            bool: True if all unfrozen and shared penalty gradients are finite. Otherwise skip
                the optimizer step and leave all gradients unchanged.
        """
        ready = super().unscale_grads(model)
        self._found_inf = self._found_inf or not ready
        return ready

    def update(self):
        """Apply one backoff or count one finite step across all checked models.

        A non-finite penalty gradient triggers backoff even without a model
        check. Otherwise, without an `unscale_grads` call, do nothing.
        """
        found_inf = self._found_inf if self._check_finite() else True
        self._found_inf = None
        self._penalty_finite.clear()
        self._penalty_overflow = False
        if found_inf is None:
            return
        if found_inf:
            self.good_steps = 0
            old_scale = self.scale
            self.scale = max(self.min_scale, self.scale / self.scale_factor)
            print(f"[AMP] Overflow detected, reducing scale from {old_scale:.2e} to {self.scale:.2e}")
            return

        self.good_steps += 1
        if (self.good_steps % self.step) == 0:
            self.scale = min(self.scale * self.scale_factor, self.max_scale)
