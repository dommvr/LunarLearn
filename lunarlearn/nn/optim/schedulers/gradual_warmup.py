from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class GradualWarmup(BaseScheduler):
    """Interpolate to multiplier times the initial value using (i+1)/W.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        warmup_epochs (int): Warmup length W.
        multiplier (float): Start from zero for 1.0 (default), otherwise
            start from the initial value.
        after_scheduler (BaseScheduler or None): Scheduler starting at its
            own index zero after warmup. By default the peak is held.
    """

    def __init__(self, target, attr_name: str, warmup_epochs, multiplier=1.0, after_scheduler=None):
        super().__init__(target, attr_name, mode='epoch')
        self.warmup_epochs = warmup_epochs
        self.multiplier = multiplier
        self.after_scheduler = after_scheduler
        self.finished = False

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        epoch = super().step(step)
        base_value = self.initial_value

        if epoch < self.warmup_epochs:
            progress = self._warmup_progress(epoch, self.warmup_epochs)
            start = 0.0 if self.multiplier == 1 else 1.0
            factor = start + (self.multiplier - start) * progress
            new_value = base_value * factor
        else:
            if self.after_scheduler is not None:
                # Hand over control to after_scheduler
                self.after_scheduler.step(epoch - self.warmup_epochs)
                new_value = getattr(self.after_scheduler.target, self.attr_name)
                self.finished = True
            else:
                new_value = base_value * self.multiplier

        super().set_new_value(new_value)
