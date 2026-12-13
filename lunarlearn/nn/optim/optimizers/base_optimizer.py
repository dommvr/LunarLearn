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
    
    def _iter_params(self, params):
        """Yield trainable Parameter objects from a params list."""
        for desc in params:
            if isinstance(desc, dict):
                param = desc["param"]
                layer = desc.get("layer", None)
            else:
                param = desc
                layer = None

            if not isinstance(param, Parameter):
                continue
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
    
    def _apply_weight_decay(self, param, layer=None, lr=None):
        """Decay the current weights in place before the gradient update.

        For enabled decay, weights change by `-lr * wd * weights`. The decay
        coefficient comes from the parameter, layer, or optimizer, in that order.
        The parameter and layer decay scales both multiply this coefficient.
        """
        wd = 0.0

        if getattr(param, "decay_exempt", False):
            return
        if getattr(param, "frozen", False):
            return
        if layer is not None:
            if getattr(layer, "decay_exempt", False):
                return
            if getattr(layer, "frozen", False):
                return
        
        if not self.enable_weight_decay:
            return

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
            return
        
        wd = wd * getattr(param, "weight_decay_scale", 1.0)
        if layer is not None:
            wd = wd * getattr(layer, "weight_decay_scale", 1.0)

        # Resolve LR if not passed
        if lr is None:
            lr = self._get_lr(param, layer)

        # Decoupled weight decay update
        param.data -= lr * wd * param.data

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
