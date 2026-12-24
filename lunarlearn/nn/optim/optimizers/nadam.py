import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Nadam(BaseOptimizer):
    """Apply NAdam with scheduled Nesterov momentum.

    For mu_t = beta1 * (1 - 0.5 * 0.96**(t * momentum_decay)), use
    products of mu through local steps t and t+1 to correct the gradient
    and first moment respectively. Scale by lr / (sqrt(v_hat) + epsilon).

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay. Defaults to 0.9.
        beta2 (float): Second moment decay. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        momentum_decay (float): Momentum schedule exponent factor. Defaults to 4e-3.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, momentum_decay=4e-3):
        super().__init__(learning_rate)
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.momentum_decay = float(momentum_decay)
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start both moments and the step count at zero and the momentum product at one."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "step": 0,
            "mu_product": xp.array(1.0, dtype=backend.DTYPE),
        }

    def step(self, params):
        """Update parameters, applying enabled decay first.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.

        Raises:
            KeyError: If an existing parameter state lacks its update count.
        """
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            # Keep layer settings when delegating the update.
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            xp = backend.get_array_module(data)
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            state["step"] += 1
            step = state["step"]
            # In-place updates keep both buffers and never store the gradient array itself
            state["m"] *= self.beta1
            state["m"] += (1 - self.beta1) * grad
            state["v"] *= self.beta2
            state["v"] += (1 - self.beta2) * (grad * grad)
            correction2 = 1 - self.beta2 ** step

            mu = self.beta1 * (1 - 0.5 * 0.96 ** (step * self.momentum_decay))
            mu_next = self.beta1 * (1 - 0.5 * 0.96 ** ((step + 1) * self.momentum_decay))
            state["mu_product"] *= mu
            # The lookahead uses one extra factor without advancing the stored product.
            product = state["mu_product"]
            # Divide the two weights first, so each array is multiplied only once.
            nesterov_m = ((1 - mu) / (1 - product) * grad
                          + mu_next / (1 - product * mu_next) * state["m"])
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            denom = xp.sqrt(state["v"])
            denom /= math.sqrt(correction2)  # sqrt(v / c2) = sqrt(v) / sqrt(c2)
            denom += self.epsilon
            data -= lr * nesterov_m / denom
