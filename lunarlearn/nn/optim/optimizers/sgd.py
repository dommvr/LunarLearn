from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class SGD(BaseOptimizer):
    """Apply the gradient update `weights -= learning_rate * grad`.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.01.
    """

    def __init__(self, learning_rate=0.01):
        super().__init__(learning_rate)

    def step(self, params):
        """Update parameters, applying enabled decay first.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.
        """
        for param, layer, custom_optim in self._iter_params(params):
            # Keep layer settings when delegating the update.
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            # Otherwise, use *this* optimizer to update it
            grad = param.grad
            data = param.data
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * grad
