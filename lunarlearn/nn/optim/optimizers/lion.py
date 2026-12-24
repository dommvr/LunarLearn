import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Lion(BaseOptimizer):
    """Apply Lion using the sign of beta1*m + (1-beta1)*g.

    Store beta2*m + (1-beta2)*g for the next update.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.01.
        beta1 (float): Retention for the sign direction. Defaults to 0.9.
        beta2 (float): Retention for momentum. Defaults to 0.99.
    """

    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.99):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.state = {}

    def _init_state(self, param, grad):
        """Start a momentum buffer with the shape of the parameter."""
        data = param.data
        xp = backend.get_array_module(data)
        return {"m": xp.zeros_like(data, dtype=backend.DTYPE)}

    def step(self, params):
        """Update parameters, applying enabled decay first.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.
        """
        xp = backend.xp
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            direction = self.beta1 * state["m"] + (1 - self.beta1) * grad
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * xp.sign(direction)
            state["m"] = self.beta2 * state["m"] + (1 - self.beta2) * grad
