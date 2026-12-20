import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler



class TanhDecay(BaseScheduler):
    """Decay with normalized tanh(alpha * (2p-1)) for progress p in [0, 1].

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        max_epochs (int): Index where progress reaches one.
        min_value (float): Lower endpoint (0.0).
        alpha (float): Steepness (5.0). Zero gives a linear ramp.
        reverse (bool): Rise from the lower endpoint if True (False).
    """

    def __init__(self, target, attr_name: str, max_epochs, min_value=0.0, alpha=5.0, reverse=False):
        super().__init__(target, attr_name, mode="epoch")
        self.max_epochs = max_epochs
        self.min_value = min_value
        self.alpha = alpha
        self.reverse = reverse

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        xp = backend.xp
        epoch = super().step(step)
        base_value = self.initial_value

        progress = self._decay_progress(epoch, 0, self.max_epochs)
        # Normalize at both endpoints. At zero steepness the limit is linear.
        x = 2 * progress - 1
        curve = xp.tanh(self.alpha * x) / xp.tanh(self.alpha) if self.alpha else x
        factor = 0.5 * (1 + curve if self.reverse else 1 - curve)
        new_value = self.min_value + (base_value - self.min_value) * factor

        super().set_new_value(new_value)
