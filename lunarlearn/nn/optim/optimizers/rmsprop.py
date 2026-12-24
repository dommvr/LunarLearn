import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class RMSProp(BaseOptimizer):
    """Subtract lr * g / (sqrt(v) + epsilon) using an EMA of squared gradients.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta (float): Squared gradient decay. Defaults to 0.9.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.0.
            Set enable_weight_decay=False to disable decay.
    """

    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8, weight_decay=0.0):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta = xp.array(beta, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.weight_decay = xp.array(weight_decay, dtype=backend.DTYPE)
        self.enable_weight_decay = True
        self.state = {}

    def _init_state(self, param, grad):
        """Track the moving average of squared gradients for each weight."""
        data = param.data
        xp = backend.get_array_module(data)
        return {"v": xp.zeros_like(data, dtype=backend.DTYPE)}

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
            state["v"] = self.beta * state["v"] + (1 - self.beta) * (grad * grad)
            lr = self._get_lr(param, layer)
            update = grad / (xp.sqrt(state["v"]) + self.epsilon)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
