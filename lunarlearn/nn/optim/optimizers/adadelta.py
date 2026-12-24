import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdaDelta(BaseOptimizer):
    """
    AdaDelta optimizer with autograd support.
    AdaDelta is an adaptive learning rate method that eliminates the need to 
    manually set a learning rate. Instead, it dynamically adapts updates using 
    a moving window of squared gradients and squared updates.
    Subtract lr * RMS(delta) / RMS(g) * g at each step.

    Args:
        learning_rate (float, optional):
            Learning rate scaling factor. Default is 1.0.
        rho (float, optional):
            Decay rate for the moving averages of squared gradients and updates. Default is 0.95.
        epsilon (float, optional):
            Small constant for numerical stability. Default is 1e-8.
    Attributes:
        state (dict):
            Per-parameter state storing accumulated squared gradients and updates.
    Methods:
        step(params: List[Union[Tensor, dict]]):
            Perform one optimization step over a list of parameters. Supports
            both raw Tensors and dictionaries containing {"param": Tensor, "layer": Layer}.
    """
    def __init__(self, learning_rate=1.0, rho=0.95, epsilon=1e-8):
        xp = backend.xp
        super().__init__(learning_rate)
        self.rho = xp.array(rho, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.state = {} # store moments per parameter

    def _init_state(self, param, grad):
        """Track squared gradients and squared updates for each weight."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "Eg2": xp.zeros_like(data, dtype=backend.DTYPE),
            "Edx2": xp.zeros_like(data, dtype=backend.DTYPE),
        }

    def step(self, params):
        """Update parameters, applying enabled decay first.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.
        """
        xp = backend.xp
        for param, layer, custom_optim in self._iter_params(params):
            # Keep layer settings when delegating the update.
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            state["Eg2"] = self.rho * state["Eg2"] + (1 - self.rho) * (grad * grad)
            rms_g = xp.sqrt(state["Eg2"] + self.epsilon)
            rms_dx = xp.sqrt(state["Edx2"] + self.epsilon)
            delta = (rms_dx / rms_g) * grad
            lr = self._get_lr(param, layer)
            update = -lr * delta
            self._apply_weight_decay(param, layer, lr)
            data += update
            state["Edx2"] = self.rho * state["Edx2"] + (1 - self.rho) * (delta * delta)
