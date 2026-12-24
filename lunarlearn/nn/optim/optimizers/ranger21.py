import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Ranger21(BaseOptimizer):
    """Apply a subset of Ranger21 (Wright and Demeure, arXiv:2106.13731,
    lessw2020/Ranger21).

    Centralize and clip gradients, then apply decoupled decay to old
    weights. Norm loss multiplies each unit by
    1 - lr*2e-4*(1 - 1/(||w||_2 + epsilon)). Take an Adam or RAdam
    step, synchronize Lookahead every k local updates via
    slow += alpha*(fast - slow), then average the resulting weights.
    Betas and ema_decay retain history.

    This subset omits positive-negative momentum (PNM), adaptive gradient
    clipping (AGC), stable weight decay, learning rate warmup and warmdown.

    A unit is an output neuron or filter, identified by Parameter.unit_axes.
    Both centering and norm loss reduce over its remaining dimensions.
    Unmarked weights keep axis 0, so a 3D tensor reduces axes 1 and 2
    even though the authors' unit_norm reduces only axis 1 for 3D.
    Thus a Conv1D filter (3D weights in torch) uses its full norm
    over input channels and kernel positions, not just input channels.
    Scalars and vectors, including parameters marked with unit_axes=(),
    skip centering and use a single norm.

    The RAdam core, weight EMA and ordinary clipping are extensions.
    We omit the authors' default denominator softplus and gradient
    normalization. Their global Lookahead counter with lookahead_mergetime=5
    is replaced by a per-parameter counter with k=6 by default.

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment retention. Defaults to 0.9.
        beta2 (float): Second moment retention. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.01.
        k (int): Lookahead interval. Defaults to 6.
        alpha (float): Lookahead interpolation factor. Defaults to 0.5.
        ema_decay (float): Weight EMA retention. Defaults to 0.999.
        use_gc (bool): Centralize multidimensional gradients. Defaults to True.
        use_radam (bool): Use RAdam (rho_t > 5) or, if False, Adam. Defaults to True.
        use_norm_loss (bool): Encourage unit norms. Defaults to True.
        use_ema (bool): Track average weights. Defaults to True.
        use_clip (bool): Enable ordinary gradient clipping. Defaults to True.
        clip_value (float or None): Absolute element limit. Defaults to 1.0.
        clip_norm (float or None): Per-tensor norm limit. Defaults to None.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    _saved_fields = BaseOptimizer._saved_fields + ("step_counter",)

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8,
                 weight_decay=0.01, k=6, alpha=0.5, ema_decay=0.999,
                 use_gc=True, use_radam=True, use_norm_loss=True, use_ema=True,
                 use_clip=True, clip_value=1.0, clip_norm=None):
        super().__init__(learning_rate)
        # Python numbers: beta1**t and rho_t are then host arithmetic in float64, not kernels
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.enable_weight_decay = True
        self.weight_decay = float(weight_decay)
        self.alpha = float(alpha)
        self.ema_decay = float(ema_decay)
        self.use_gc = use_gc
        self.use_radam = use_radam
        self.use_norm_loss = use_norm_loss
        self.use_ema = use_ema
        self.use_clip = use_clip
        self.clip_value = clip_value
        self.clip_norm = clip_norm
        self.k = k
        self.t = 0
        self.step_counter = 0
        self.rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
        self.state = {}

    def _centralize_grad(self, param):
        g = param.grad
        axes = self._unit_reduce_axes(param)
        if axes is not None:
            return g - g.mean(axis=axes, keepdims=True)
        return g

    def _clip_grad(self, g):
        xp = backend.xp
        if self.clip_value is not None:
            g = xp.clip(g, -self.clip_value, self.clip_value)
        if self.clip_norm is not None:
            norm = xp.linalg.norm(g)
            if norm > self.clip_norm:
                g = g * (self.clip_norm / (norm + 1e-6))
        return g

    def _init_state(self, param, grad):
        """Start moments, count and Lookahead weights, plus a separate EMA copy when enabled."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "step": 0,
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "slow": data.copy(),
            "ema": data.copy() if self.use_ema else None,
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
        self.step_counter += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            data = param.data
            xp = backend.get_array_module(data)
            grad = self._centralize_grad(param) if self.use_gc else param.grad
            if self.use_clip:
                grad = self._clip_grad(grad)
            lr = self._get_lr(param, layer)
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            state["step"] += 1
            step = state["step"]
            # In-place updates keep both buffers and never store or change the gradient array itself
            state["m"] *= self.beta1
            state["m"] += (1 - self.beta1) * grad
            state["v"] *= self.beta2
            state["v"] += (1 - self.beta2) * (grad * grad)
            correction1 = 1 - self.beta1 ** step
            beta2_t = self.beta2 ** step
            if self.use_radam:
                # Both terms are close to rho_inf in the first steps, so float32 would lose the difference.
                rho_t = self.rho_inf - 2.0 * step * beta2_t / (1.0 - beta2_t)
                if rho_t > 5:
                    r_t = math.sqrt(((rho_t - 4.0) * (rho_t - 2.0) * self.rho_inf) /
                                    ((self.rho_inf - 4.0) * (self.rho_inf - 2.0) * rho_t))
                    scale = r_t * math.sqrt(1 - beta2_t) / correction1
                    update = scale * state["m"] / (xp.sqrt(state["v"]) + self.epsilon)
                else:
                    update = state["m"] / correction1
            else:
                denom = xp.sqrt(state["v"])
                denom /= math.sqrt(1 - beta2_t)  # sqrt(v / c2) = sqrt(v) / sqrt(c2)
                denom += self.epsilon
                update = state["m"] / correction1
                update /= denom

            self._apply_weight_decay(param, layer, lr)
            if self.use_norm_loss:
                # Pull each unit toward norm one after decay and before the fast step.
                axes = self._unit_reduce_axes(param)
                norm = xp.sqrt(xp.sum(data * data, axis=axes, keepdims=True))
                penalty = 2e-4 * (1 - 1 / (norm + self.epsilon))
                data *= 1 - lr * penalty
            data -= lr * update
            if step % self.k == 0:
                state["slow"] += self.alpha * (data - state["slow"])
                data[...] = state["slow"]
            if self.use_ema:
                state["ema"] *= self.ema_decay
                state["ema"] += (1 - self.ema_decay) * data

    def swap_weights_with_ema(self, params):
        """Swap weights with existing EMA values. Call twice to restore.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from Module.parameters(with_layer=True). Frozen weights and
                weights without gradients participate if they have an EMA.
        """
        if not self.use_ema:
            return
        for param, _ in self._parameter_entries(params):
            if self.state.get(param, {}).get("ema") is None:
                continue
            param.data, self.state[param]["ema"] = self.state[param]["ema"], param.data