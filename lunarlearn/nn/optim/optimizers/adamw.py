import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.adam import _try_adam_kernel
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdamW(BaseOptimizer):
    """Apply Adam with decoupled weight decay.

    Each step multiplies the old weights by `1 - lr * weight_decay` before
    subtracting the adaptive update. Bias correction uses each parameter's
    update count. Set `enable_weight_decay=False` to disable decay.

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay rate. Defaults to 0.9.
        beta2 (float): Second moment decay rate. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.01.

    Attributes:
        t (int): Number of calls to `step`.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999,
                 epsilon=1e-8, weight_decay=0.01):
        super().__init__(learning_rate)
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.weight_decay = float(weight_decay)
        self.enable_weight_decay = True
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start both gradient moments and the local update count at zero."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "step": 0,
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
            # Otherwise, use *this* optimizer to update it
            grad = param.grad
            data = param.data
            xp = backend.get_array_module(data)
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            step = state["step"] + 1
            state["step"] = step
            if _try_adam_kernel(self, param, layer, state):
                continue

            # In-place updates keep both buffers and never store the gradient array itself
            state["m"] *= self.beta1
            state["m"] += (1 - self.beta1) * grad
            state["v"] *= self.beta2
            state["v"] += (1 - self.beta2) * (grad * grad)
            correction1 = 1 - self.beta1 ** step
            correction2 = 1 - self.beta2 ** step
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            denom = xp.sqrt(state["v"])
            denom /= math.sqrt(correction2)  # sqrt(v / c2) = sqrt(v) / sqrt(c2)
            denom += self.epsilon
            data -= (lr / correction1) * state["m"] / denom
