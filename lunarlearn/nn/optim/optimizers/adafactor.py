import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdaFactor(BaseOptimizer):
    """Apply AdaFactor with RMS clipping and local step counts.

    For a matrix, approximate the second moment by outer(row, col)
    divided by mean(row). Other shapes use a full second moment.
    Divide the gradient by its estimated RMS per entry, then limit
    the RMS of the whole direction to one.

    Args:
        learning_rate (float): Base rate. Defaults to 0.001.
        beta2 (float or None): None (default) uses the full 1 - t**(-0.8)
            schedule. A number caps this retention at the given value,
            including when beta2=0.999.
        epsilon (float): Floor for the row mean and root of the
            estimated variance. Defaults to 1e-8.
        relative_step (bool): Use min(lr, 1/sqrt(t)) times the parameter
            RMS floored at 0.001 (default True). False uses lr directly.
            Weight decay always uses the unadjusted effective rate.
    """

    def __init__(self, learning_rate=1e-3, beta2=None, epsilon=1e-8, relative_step=True):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta2 = beta2
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.relative_step = relative_step
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Track local steps and row/column means for matrices or a full second moment otherwise."""
        data = param.data
        xp = backend.get_array_module(data)
        if data.ndim == 2:
            state = {
                "row_avg": xp.zeros(data.shape[0], dtype=backend.DTYPE),
                "col_avg": xp.zeros(data.shape[1], dtype=backend.DTYPE),
            }
        else:
            state = {"v": xp.zeros_like(data, dtype=backend.DTYPE)}

        state["step"] = 0
        return state

    def step(self, params):
        """Update parameters in place after any enabled weight decay.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from Module.parameters(with_layer=True).
        """
        xp = backend.xp
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            lr = self._get_lr(param, layer)

            # Initialize state
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)

            state = self.state[param]
            state["step"] += 1
            t = state["step"]
            beta2 = 1 - t ** -0.8
            if self.beta2 is not None:
                beta2 = min(beta2, self.beta2)
            rate = lr
            if self.relative_step:
                rms = xp.sqrt(xp.mean(data * data))
                rate = xp.minimum(lr, t ** -0.5) * xp.maximum(rms, 1e-3)

            # Update second moment estimates
            if data.ndim == 2:
                g2 = grad * grad
                state["row_avg"] = beta2 * state["row_avg"] + (1 - beta2) * xp.mean(g2, axis=1)
                state["col_avg"] = beta2 * state["col_avg"] + (1 - beta2) * xp.mean(g2, axis=0)
                mean = xp.maximum(xp.mean(state["row_avg"]), self.epsilon)
                v_hat = xp.outer(state["row_avg"], state["col_avg"]) / mean
            else:
                state["v"] = beta2 * state["v"] + (1 - beta2) * (grad * grad)
                v_hat = state["v"]

            update = grad / xp.maximum(xp.sqrt(v_hat), self.epsilon)
            update /= xp.maximum(1, xp.sqrt(xp.mean(update * update)))
            self._apply_weight_decay(param, layer, lr)
            data -= rate * update
