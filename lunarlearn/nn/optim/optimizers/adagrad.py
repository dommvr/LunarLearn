import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdaGrad(BaseOptimizer):
    """Accumulate squared gradients G and subtract lr * g / (sqrt(G) + epsilon).

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        epsilon (float): Stability constant. Defaults to 1e-8.
    """

    def __init__(self, learning_rate=1e-3, epsilon=1e-8):
        xp = backend.xp
        super().__init__(learning_rate)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.state = {}

    def _init_state(self, param, grad):
        """Accumulate the sum of squared gradients for each weight."""
        data = param.data
        xp = backend.get_array_module(data)
        return {"G": xp.zeros_like(data, dtype=backend.DTYPE)}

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
            state["G"] += grad * grad
            lr = self._get_lr(param, layer)
            update = grad / (xp.sqrt(state["G"]) + self.epsilon)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
