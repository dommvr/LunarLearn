import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class FlatAnnealing(BaseScheduler):
    """Hold the initial value, then follow a half cosine to the minimum.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        max_epochs (int): Final decay index.
        flat_fraction (float): Fraction spent at the initial value (0.3).
        min_value (float): Value at and after max_epochs (0.0).

    Raises:
        ValueError: If flat_fraction is outside its valid range.
    """

    def __init__(self, target, attr_name: str, max_epochs, flat_fraction=0.3, min_value=0.0):
        if not (0 <= flat_fraction <= 1):
            raise ValueError(f"flat_fraction must be in [0, 1], got {flat_fraction}")
        super().__init__(target, attr_name, mode='epoch')
        self.max_epochs = max_epochs
        self.flat_fraction = flat_fraction
        self.min_value = min_value
        self.flat_epochs = int(flat_fraction * max_epochs)

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        xp = backend.xp
        epoch = super().step(step)
        base_value = self.initial_value

        if epoch < self.flat_epochs:
            # Flat phase
            new_value = base_value
        else:
            # Cosine annealing phase
            progress = self._decay_progress(epoch, self.flat_epochs, self.max_epochs)
            cos_inner = xp.pi * progress
            factor = 0.5 * (1 + xp.cos(cos_inner))
            new_value = self.min_value + (base_value - self.min_value) * factor

        super().set_new_value(new_value)