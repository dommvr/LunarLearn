from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class AdaS(BaseScheduler):
    """Scale the current value on a new best loss or after consecutive misses.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        min_value (float): Lower bound on decreases (1e-5).
        max_value (float): Upper bound on increases (1e-2).
        patience (int): Misses before a decrease (3).
        factor_down (float): Multiplier after patience runs out (0.5).
        factor_up (float): Multiplier on improvement (1.1).
        mode (str): Update by "epoch" (default) or "step".
    """

    requires_metric = True

    def __init__(self, target, attr_name: str, min_value=1e-5, max_value=1e-2, patience=3,
                 factor_down=0.5, factor_up=1.1, mode='epoch'):
        super().__init__(target, attr_name, mode=mode)
        self.min_value = min_value
        self.max_value = max_value
        self.patience = patience
        self.factor_down = factor_down  # reduction factor
        self.factor_up = factor_up      # increase factor
        self.best_loss = float('inf')
        self.num_bad_epochs = 0

    def step(self, current_loss=None, step=None):
        """Use scalar current_loss at step (int or None). Return the current value if loss is missing."""
        super().step(step)
        base_value = self.get_value()

        if current_loss is None:
            return base_value

        if current_loss < self.best_loss:
            # Loss improved → possibly increase LR
            self.best_loss = current_loss
            self.num_bad_epochs = 0
            new_value = min(base_value * self.factor_up, self.max_value)
        else:
            # Loss did not improve
            self.num_bad_epochs += 1
            if self.num_bad_epochs < self.patience:
                return
            new_value = max(base_value * self.factor_down, self.min_value)
            self.num_bad_epochs = 0

        super().set_new_value(new_value)
