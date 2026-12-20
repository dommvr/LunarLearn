import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class WarmCosineAnnealing(BaseScheduler):
    """Scale by (i+1)/W during warmup, then decay along a half cosine.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        warmup_epochs (int): Warmup length W.
        max_epochs (int): Final decay index.
        min_value (float): Value at and after max_epochs (0.0).

    Raises:
        ValueError: If warmup_epochs is outside its valid range.
    """

    def __init__(self, target, attr_name: str, warmup_epochs, max_epochs, min_value=0.0):
        if not (0 <= warmup_epochs <= max_epochs):
            raise ValueError(f"warmup_epochs must be in [0, {max_epochs}], got {warmup_epochs}")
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
            # Linear warmup: from 0 → base_lr
            factor = self._warmup_progress(epoch, self.warmup_epochs)
            new_value = base_value * factor
        else:
            # Cosine decay: from base_lr → min_lr
            progress = self._decay_progress(epoch, self.warmup_epochs, self.max_epochs)
            cos_inner = xp.pi * progress
            factor = 0.5 * (1 + xp.cos(cos_inner))
            new_value = self.min_value + (base_value - self.min_value) * factor

        super().set_new_value(new_value)

