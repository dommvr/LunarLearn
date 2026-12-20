from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class LinearWarmup(BaseScheduler):
    """Interpolate from the minimum to the initial value, then decay linearly.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        warmup_epochs (int): Length W of the ramp with fraction (i+1)/W.
        total_epochs (int): Final decay index.
        min_value (float): Lower endpoint of both ramps (0.0).

    Raises:
        ValueError: If warmup_epochs is outside its valid range.
    """

    def __init__(self, target, attr_name: str, warmup_epochs, total_epochs, min_value=0.0):
        if not (0 <= warmup_epochs <= total_epochs):
            raise ValueError(f"warmup_epochs must be in [0, {total_epochs}], got {warmup_epochs}")
        super().__init__(target, attr_name, mode='epoch')
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_value = min_value

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        epoch = super().step(step)
        base_value = self.initial_value

        if epoch < self.warmup_epochs:
            # Linear warmup: LR increases from 0 (or min_lr) to initial LR
            factor = self._warmup_progress(epoch, self.warmup_epochs)
            new_value = self.min_value + factor * (base_value - self.min_value)
        else:
            # Linear decay after warmup
            factor = 1 - self._decay_progress(epoch, self.warmup_epochs, self.total_epochs)
            new_value = self.min_value + factor * (base_value - self.min_value)

        super().set_new_value(new_value)
