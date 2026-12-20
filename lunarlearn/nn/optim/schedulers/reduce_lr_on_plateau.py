from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class ReduceLROnPlateau(BaseScheduler):
    """Multiply the current value by factor when a metric stops improving.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        mode (str): Minimize ("min", default) or maximize ("max").
        factor (float): Reduction multiplier (0.1).
        patience (int): Unimproved epochs tolerated (10).
        min_value (float): Lower bound (1e-6).
        threshold (float): Absolute improvement required (1e-4).
        cooldown (int): Full epochs exempt from patience after a cut (0).
    """

    requires_metric = True

    def __init__(self, target, attr_name: str, mode='min', factor=0.1, patience=10, min_value=1e-6, threshold=1e-4, cooldown=0):
        super().__init__(target, attr_name, mode='epoch')
        self.metric_mode = mode
        self.factor = factor
        self.patience = patience
        self.min_value = min_value
        self.threshold = threshold
        self.cooldown = cooldown

        self.best = float('inf') if mode == 'min' else float('-inf')
        self.num_bad_epochs = 0
        self.cooldown_counter = 0

    def load_state_dict(self, state):
        """Restore counters and accept legacy states with a missing or unset best."""
        super().load_state_dict(state)
        if state.get("best") is None:
            self.best = float('inf') if self.metric_mode == 'min' else float('-inf')

    def step(self, current_metric):
        """Update from a scalar metric. NaN counts as a miss even on the first call."""
        improved = ((self.metric_mode == 'min' and current_metric < self.best - self.threshold) or
                    (self.metric_mode == 'max' and current_metric > self.best + self.threshold))

        if improved:
            self.best = current_metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0  # reset counter during cooldown

        if self.num_bad_epochs > self.patience:
            old_value = super().get_value()
            new_value = max(old_value * self.factor, self.min_value)
            if new_value < old_value:
                super().set_new_value(new_value)
                self.cooldown_counter = self.cooldown
                self.num_bad_epochs = 0  # reset counter after LR reduction
