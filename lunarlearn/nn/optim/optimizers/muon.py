from math import prod

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Muon(BaseOptimizer):
    """Orthogonalize matrix momentum and use SGD momentum for vectors.

    Arrange weights as (A output units, B remaining entries per unit).
    For momentum mu, the damped buffer is b = mu*b + (1-mu)*g.
    Use (1-mu)*g + mu*b with Nesterov, or b alone. Newton-Schulz
    approximates the polar factor in master precision. Multiply the
    learning rate by sqrt(max(1, A/B)) for this update only.

    Scalars, vectors and parameters marked with unit_axes=() retain
    their shape. Use undamped SGD momentum b = mu*b + g and direction
    g + mu*b with Nesterov, or b alone, without orthogonalization or
    rate scaling. This differs from the authors' recommendation to use
    AdamW for vectors. Assign AdamW to param.optimizer to delegate biases.
    Both paths apply decoupled decay to old weights at the base rate
    adjusted for parameter and layer settings.

    Args:
        learning_rate (float): Base rate. Defaults to 0.001.
        weight_decay (float): Decoupled decay. Defaults to 0.1.
        momentum (float): Buffer retention. Defaults to 0.95.
        nesterov (bool): Use Nesterov momentum. Defaults to True.
        ns_steps (int): Newton-Schulz iterations. Defaults to 5.
        epsilon (float): Frobenius norm floor. Defaults to 1e-7.
    """

    def __init__(self, learning_rate=0.001, weight_decay=0.1, momentum=0.95,
                 nesterov=True, ns_steps=5, epsilon=1e-7):
        super().__init__(learning_rate)
        self.enable_weight_decay = True
        self.weight_decay = backend.xp.array(weight_decay, dtype=backend.DTYPE)
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.epsilon = epsilon
        self.t = 0
        self.state = {}

    def _orthogonalize(self, matrix):
        """Iterate on the shorter side to keep the Gram matrix small."""
        xp = backend.xp
        tall = matrix.shape[0] > matrix.shape[1]
        x = matrix.T if tall else matrix
        x = x / xp.maximum(xp.linalg.norm(x), self.epsilon)
        for _ in range(self.ns_steps):
            gram = x @ x.T
            polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
            x = 3.4445 * x + polynomial @ x
        return x.T if tall else x

    def _init_state(self, param, grad):
        """Store momentum in the original parameter shape, before any matrix reshaping."""
        data = param.data
        xp = backend.get_array_module(data)
        return {"m": xp.zeros_like(data, dtype=backend.DTYPE)}

    def step(self, params):
        """Update parameters in place.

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

            axes = self._unit_reduce_axes(param)
            if param not in self.state:
                self.state[param] = self._init_state(param, param.grad)
            buffer = self.state[param]["m"]
            gradient = param.grad if axes is None else (1 - self.momentum) * param.grad
            buffer *= self.momentum
            buffer += gradient
            direction = gradient + self.momentum * buffer if self.nesterov else buffer

            lr = self._get_lr(param, layer)
            rate = lr
            if axes is not None:
                # Move all within-unit axes to the end and undo after NS.
                trailing = tuple(range(direction.ndim - len(axes), direction.ndim))
                ordered = xp.moveaxis(direction, axes, trailing)
                width = prod(direction.shape[axis] for axis in axes)
                matrix = ordered.reshape(-1, width)
                rate = lr * max(1, matrix.shape[0] / width) ** 0.5
                update = self._orthogonalize(matrix).reshape(ordered.shape)
                direction = xp.moveaxis(update, trailing, axes)

            self._apply_weight_decay(param, layer, lr)
            param.data -= rate * direction
