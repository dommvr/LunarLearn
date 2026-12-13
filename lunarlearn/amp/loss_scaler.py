import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor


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
                if k not in init_params and k != "layers"
            }
        }

    @classmethod
    def from_config(cls, config):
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
        from lunarlearn.amp.amp import _suspend_casting

        with _suspend_casting():
            if loss.dtype == backend.C_DTYPE:
                loss = loss.astype(backend.DTYPE, copy=False)
            return loss * self.scale

    def _iter_grads(self, model):
        """Yield each gradient array once, even for shared parameters."""
        seen = set()
        for param_desc in model.parameters(with_layer=True):
            p = param_desc["param"] if isinstance(param_desc, dict) else param_desc
            grad = getattr(p, "grad", None)
            if grad is not None and id(grad) not in seen:
                seen.add(id(grad))
                yield grad

    def check_if_safe(self, model) -> bool:
        """Return True if every element of the model's gradients is finite.

        Args:
            model (Module): Model whose parameters hold NumPy or CuPy gradients.
        """
        for grad in self._iter_grads(model):
            xp = backend.get_array_module(grad)
            # A sum can overflow even when every individual gradient is finite.
            if not xp.isfinite(grad).all():
                return False
        return True
    
    def unscale_grads(self, model) -> bool:
        """Divide finite gradients by the loss scale in place.

        Args:
            model (Module): Model with gradients of the scaled loss.

        Returns:
            bool: True if safe to step. Non-finite gradients leave all arrays
            unchanged and return False.
        """
        if not self.check_if_safe(model):
            return False
        for grad in self._iter_grads(model):
            grad /= self.scale
        return True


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

    Automatically adjusts the scale factor based on gradient statistics.
    If overflow (NaN/Inf) is detected, the scale is reduced. If several consecutive
    steps are successful, the scale is increased — allowing better utilization of
    float16 range over time.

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

    def state_dict(self):
        """Return a snapshot of the scale, growth progress and scaling policy.

        Returns:
            dict: Scalar values sufficient to resume between optimizer steps.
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

    def unscale_grads(self, model) -> bool:
        """
        Unscale gradients and dynamically adjust the scaling factor.

        - If any gradient is NaN or Inf, the scale is decreased and the optimizer step is skipped.
        - If gradients are finite for a number of steps (`step`), the scale is increased.

        Args:
            model (Module): Model with gradients of the scaled loss.

        Returns:
            bool: True if gradients are finite (safe to proceed with optimizer step),
                  False if overflow was detected (optimizer step should be skipped).
        """
        # Divide by the scale used for this backward pass before updating it.
        if not super().unscale_grads(model):
            self.good_steps = 0
            old_scale = self.scale
            self.scale = max(self.min_scale, self.scale / self.scale_factor)
            print(f"[AMP] Overflow detected, reducing scale from {old_scale:.2e} to {self.scale:.2e}")
            return False

        self.good_steps += 1
        if (self.good_steps % self.step) == 0:
            self.scale = min(self.scale * self.scale_factor, self.max_scale)

        return True
