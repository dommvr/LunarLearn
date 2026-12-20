import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter
import copy


class BaseOptimizer(Stateful):
    def __init__(self, learning_rate):
        xp = backend.xp
        self.learning_rate = xp.array(learning_rate, dtype=backend.DTYPE)

        self.scheduler = None
        self.enable_weight_decay = False

    def state_dict(self):
        out = {
            "learning_rate": self.learning_rate,
            "enable_weight_decay": self.enable_weight_decay
        }

        if self.scheduler is not None:
            out["scheduler"] = self.scheduler.state_dict()

        if getattr(self, "weight_decay", None) is not None:
            out["weight_decay"] = self.weight_decay
        if getattr(self, "t", None) is not None:
            out["t"] = self.t
        if getattr(self, "state", None) is not None:
            out["state"] = copy.deepcopy(self.state)

        return out

    def load_state_dict(self, state):
        xp = backend.xp
        if "learning_rate" in state:
            self.learning_rate = xp.array(state["learning_rate"], dtype=self.learning_rate.dtype)
        if "weight_decay" in state:
            if hasattr(self, "weight_decay"):
                self.weight_decay = state["weight_decay"]
        if "enable_weight_decay" in state:
            self.enable_weight_decay = state["enable_weight_decay"]
        if "t" in state:
            if hasattr(self, "t"):
                self.t = state["t"]
        if "state" in state:
            if hasattr(self, "state"):
                self.state = copy.deepcopy(state["state"])
        if "scheduler" in state and self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
    
    @staticmethod
    def _unit_reduce_axes(param):
        """Return axes within one output unit, or None for a scalar or vector.

        A bias of shape (out, 1) with unit_axes=() is a single vector.
        A dense (out, in) matrix reduces axis 1, its transpose axis 0.
        Grouped kernels (G, out, in, *k) keep axes (0, 1), transposed
        kernels (G, in, out, *k) keep (0, 2). Unmarked weights keep axis 0.
        """
        ndim = param.data.ndim
        if ndim <= 1 or param.unit_axes == ():
            return None
        units = param.unit_axes if param.unit_axes is not None else (0,)
        return tuple(axis for axis in range(ndim) if axis not in units)

    @staticmethod
    def _parameter_entries(params):
        """Unpack parameters and optional layer context without training filters."""
        for desc in params:
            if isinstance(desc, dict):
                param = desc["param"]
                layer = desc.get("layer", None)
            else:
                param = desc
                layer = None

            if isinstance(param, Parameter):
                yield param, layer

    def _iter_params(self, params):
        """Yield trainable parameters with gradients and optimizer overrides."""
        for param, layer in self._parameter_entries(params):
            if param.grad is None:
                continue

            # Skip frozen parameters
            if getattr(param, "frozen", False):
                continue
            if layer is not None and getattr(layer, "frozen", False):
                continue

            # Priority: per-param optimizer > per-layer optimizer > global optimizer
            custom_optim = param.optimizer or (layer.optimizer if layer else None)

            yield param, layer, custom_optim
    
    def _get_lr(self, param, layer=None):
        """Compute the effective learning rate without changing the configured rate.

        A parameter's base rate takes precedence over the layer's base rate,
        then the optimizer's rate. A non-default parameter scale overrides the
        layer scale. The default scale is 1.0.
        """
        if getattr(param, "base_lr", None) is not None:
            lr = param.base_lr
        elif layer is not None and getattr(layer, "base_lr", None) is not None:
            lr = layer.base_lr
        else:
            lr = self.learning_rate

        scale = getattr(param, "lr_scale", 1.0)
        if scale == 1.0 and layer is not None:
            scale = getattr(layer, "lr_scale", 1.0)

        return lr * scale
    
    def _get_weight_decay(self, param, layer=None):
        """Return the scaled parameter, layer or optimizer decay without changing weights."""
        if not self.enable_weight_decay:
            return 0.0
        for source in (param, layer):
            if getattr(source, "decay_exempt", False) or getattr(source, "frozen", False):
                return 0.0

        wd = 0.0
        # 1. Per-param setting
        if getattr(param, "weight_decay", None) is not None:
            wd = param.weight_decay

        # 2. Per-layer setting
        elif layer is not None and getattr(layer, "weight_decay", None) is not None:
            wd = layer.weight_decay

        # 3. Global optimizer default
        elif hasattr(self, "weight_decay"):
            wd = self.weight_decay

        # If no weight decay, bail out
        if wd == 0.0:
            return 0.0

        wd = wd * getattr(param, "weight_decay_scale", 1.0)
        if layer is not None:
            wd = wd * getattr(layer, "weight_decay_scale", 1.0)

        return wd

    def _apply_weight_decay(self, param, layer=None, lr=None):
        """Subtract lr * wd * weights in place before the gradient update."""
        wd = self._get_weight_decay(param, layer)
        if wd == 0.0:
            return

        # Resolve LR if not passed
        if lr is None:
            lr = self._get_lr(param, layer)

        # Decoupled weight decay update
        param.data -= lr * wd * param.data

    def _init_state(self, param, grad):
        """Return fresh buffers and counters for one parameter and its first gradient."""
        raise NotImplementedError

    def step(self, params):
        """Update parameters based on their gradients."""
        raise NotImplementedError

    def zero_grad(self, params):
        """Clear gradients by setting them to None.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.
        """
        for desc in params:
            param = desc["param"] if isinstance(desc, dict) else desc
            if isinstance(param, Parameter) and param.requires_grad:
                param.grad = None
