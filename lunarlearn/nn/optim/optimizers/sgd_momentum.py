import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class SGDMomentum(BaseOptimizer):
    """Apply stochastic gradient descent with an exponential average of gradients.

    Each update uses `v = beta * v + (1 - beta) * grad` and subtracts
    `learning_rate * v` from the weights.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.01.
        beta (float): Momentum coefficient. Defaults to 0.9.
    """

    def __init__(self, learning_rate=0.01, beta=0.9):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta = xp.array(beta, dtype=backend.DTYPE)
        self.state = {}

    def step(self, params):
        """Update parameters or layer descriptors, applying enabled decay first."""
        xp = backend.xp
        for param, layer, custom_optim in self._iter_params(params):
            # If param has its own optimizer → delegate and skip
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([param])
                continue
            # Otherwise, use *this* optimizer to update it
            grad = param.grad
            data = param.data
            if param not in self.state:
                self.state[param] = {"v": xp.zeros_like(data, dtype=backend.DTYPE)}
            state = self.state[param]
            state["v"] = self.beta * state["v"] + (1 - self.beta) * grad
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * state["v"]
