import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class WarmRestartsCosineAnnealing(BaseScheduler):
    """Repeat half-cosine decays, returning to the peak at each restart.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        min_value (float): Lower bound of each cosine.
        max_value (float): Peak at the start of each cycle.
        milestone (int): First cycle length in epochs.
        multiplier (int): Cycle length multiplier at each restart (1).

    Raises:
        ValueError: If milestone or multiplier is outside its valid range.
    """

    def __init__(self, target, attr_name: str, min_value, max_value, milestone, multiplier=1):
        if not (milestone > 0):
            raise ValueError(f"milestone must be positive, got {milestone}")
        if not (multiplier >= 1):
            raise ValueError(f"multiplier must be at least 1, got {multiplier}")
        super().__init__(target, attr_name, mode='epoch')
        self.min_value = min_value
        self.max_value = max_value
        self.milestone = milestone
        self.multiplier = multiplier

    def step(self, step=None):
        """Update in place at a zero-based epoch (int), advancing if omitted."""
        xp = backend.xp
        epoch = super().step(step)

        T_i = self.milestone
        t_curr = epoch
        while t_curr >= T_i:
            t_curr -= T_i
            T_i *= self.multiplier
        factor = 0.5 * (1 + xp.cos(xp.pi * t_curr / T_i))
        new_value = self.min_value + (self.max_value - self.min_value) * factor
        
        super().set_new_value(new_value)