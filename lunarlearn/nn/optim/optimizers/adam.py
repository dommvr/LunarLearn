import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.backend import kernels
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


def _try_adam_kernel(optimizer, param, layer, state):
    """Update one eligible parameter for Adam or AdamW, otherwise leave it untouched."""
    data, grad = param.data, param.grad
    if not kernels.usable(data, grad, state["m"], state["v"]):
        return False

    # Bias correction uses host numbers. Never convert a device array here.
    if (backend.is_array(optimizer.beta1) or backend.is_array(optimizer.beta2)
            or backend.is_array(optimizer.epsilon)):
        return False

    # An array decay may require a device read even for the zero check.
    if optimizer.enable_weight_decay and any(
        backend.is_array(getattr(source, "weight_decay", None)) for source in (param, layer, optimizer)
    ):
        return False
    decay = optimizer._get_weight_decay(param, layer)
    if backend.is_array(decay):
        return False

    # Match _get_lr precedence but fuse the scalar multiply into the update.
    lr = param.base_lr
    if lr is None:
        lr = getattr(layer, "base_lr", None)
    if lr is None:
        lr = optimizer.learning_rate
    scale = param.lr_scale
    if layer is not None and not backend.is_array(scale) and scale == 1.0:
        scale = getattr(layer, "lr_scale", 1.0)
    if backend.is_array(scale):
        lr, scale = optimizer._get_lr(param, layer), 1.0
    kernels.adam_step(data, grad, state["m"], state["v"], lr, optimizer.beta1, optimizer.beta2,
                      optimizer.epsilon, decay, state["step"], scale)
    return True


class Adam(BaseOptimizer):
    """
    Adam optimizer with autograd support.
    This optimizer implements the Adam algorithm, which combines momentum
    and adaptive learning rates for each parameter. It is widely used for
    training deep learning models due to its fast convergence and robustness.
    The update subtracts `lr * m_hat / (sqrt(v_hat) + epsilon)`, where the
    moment estimates are bias-corrected using each parameter's update count.

    With g the gradient and t the update count of the parameter:

        m = beta1 * m + (1 - beta1) * g          m_hat = m / (1 - beta1**t)
        v = beta2 * v + (1 - beta2) * g**2       v_hat = v / (1 - beta2**t)

    `step` writes m, v and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float, optional):
            Initial learning rate. Default is 0.001.
        beta1 (float, optional):
            Exponential decay rate for the first moment estimates. Default is 0.9.
        beta2 (float, optional):
            Exponential decay rate for the second moment estimates. Default is 0.999.
        epsilon (float, optional):
            Small constant for numerical stability. Default is 1e-8.
    Attributes:
        state (dict):
            First and second moment estimates and update counts by parameter.
        t (int):
            Number of calls to `step`, retained for callers that track optimizer steps.
    """
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.t = 0
        self.state = {}  # store moments per parameter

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

            # Both corrections are numbers, so they can move from the arrays m_hat and v_hat
            # to the rate and the square root: sqrt(v / c2) = sqrt(v) / sqrt(c2).
            correction1 = 1 - self.beta1 ** step
            correction2 = 1 - self.beta2 ** step

            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)

            xp = backend.get_array_module(data)
            denom = xp.sqrt(state["v"])
            denom /= math.sqrt(correction2)
            denom += self.epsilon  # after the root, as in sqrt(v_hat) + epsilon
            data -= (lr / correction1) * state["m"] / denom
