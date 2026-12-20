import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class ExponentialWarmup(BaseScheduler):
    """Scale by expm1((i+1)/W)/expm1(1), then hold or decay linearly.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        warmup_epochs (int): Warmup length W.
        max_epochs (int or None): Final decay index, or None to hold the peak.
        min_value (float): Value at and after max_epochs (0.0).

    Raises:
        ValueError: If warmup_epochs is outside its valid range.
    """

    def __init__(self, target, attr_name, warmup_epochs, max_epochs=None, min_value=0.0):
        if not (warmup_epochs >= 0 and (max_epochs is None or warmup_epochs <= max_epochs)):
            raise ValueError(f"warmup_epochs must be nonnegative and within max_epochs={max_epochs}, got {warmup_epochs}")
        super().__init__(target, attr_name, mode='epoch')
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_value = min_value

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        xp = backend.xp
        epoch = super().step(step)
        base_value = self.initial_value

        if epoch < self.warmup_epochs:
            progress = self._warmup_progress(epoch, self.warmup_epochs)
            factor = xp.expm1(progress) / xp.expm1(1.0)
            new_value = base_value * factor
        else:
            # Optionally keep flat or decay to min_lr
            if self.max_epochs is None:
                new_value = base_value
            else:
                progress = self._decay_progress(epoch, self.warmup_epochs, self.max_epochs)
                new_value = self.min_value + (base_value - self.min_value) * (1 - progress)

        super().set_new_value(new_value)
