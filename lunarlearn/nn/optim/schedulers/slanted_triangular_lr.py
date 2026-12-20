from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler



class SlantedTriangularLR(BaseScheduler):
    """Rise linearly from initial_value / ratio to the initial value and back.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        max_epochs (int): Final decay index.
        cut_frac (float): Fraction before the peak (0.1).
        ratio (float): Peak divided by minimum (32).

    Raises:
        ValueError: If cut_frac is outside its valid range.
    """

    def __init__(self, target, attr_name: str, max_epochs, cut_frac=0.1, ratio=32):
        if not (0 <= cut_frac <= 1):
            raise ValueError(f"cut_frac must be in [0, 1], got {cut_frac}")
        super().__init__(target, attr_name, mode="epoch")
        self.max_epochs = max_epochs
        self.cut_frac = cut_frac
        self.ratio = ratio
        self.min_value = self.initial_value / ratio

        self.cut_epoch = int(self.max_epochs * self.cut_frac)

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        epoch = super().step(step)
        base_value = self.initial_value

        if epoch < self.cut_epoch:
            # Linearly increase from min_lr → base_lr
            factor = epoch / max(1, self.cut_epoch)
            new_value = self.min_value + factor * (base_value - self.min_value)
        else:
            # Linearly decrease from base_lr → min_lr
            factor = self._decay_progress(epoch, self.cut_epoch, self.max_epochs)
            new_value = self.min_value + (1 - factor) * (base_value - self.min_value)

        super().set_new_value(new_value)