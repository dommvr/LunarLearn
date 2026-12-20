import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class CyclicLR(BaseScheduler):
    """Cycle between two values in equal rising and falling half-cycles.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        base_value (float): Lower bound.
        max_value (float): Peak before amplitude scaling.
        step_size (int): Steps per half-cycle.
        mode (str): Keep amplitude ("triangular", default), halve it each
            cycle ("triangular2") or scale by gamma**step ("exp_range").
        gamma (float): Per-step amplitude multiplier (1.0).
    """

    def __init__(self, target, attr_name: str, base_value, max_value, step_size, mode="triangular", gamma=1.0):
        super().__init__(target, attr_name, mode='step')
        self.base_value = base_value
        self.max_value = max_value
        self.step_size = step_size
        self.cycle_mode = mode
        self.gamma = gamma

    def step(self, step=None):
        """Update in place at a zero-based step (int), advancing if omitted.

        Raises:
            ValueError: If the cycle mode is unknown.
        """
        xp = backend.xp
        iteration = super().step(step)
        # Compute cycle index
        cycle = xp.floor(1 + iteration / (2 * self.step_size))
        x = xp.abs(iteration / self.step_size - 2 * cycle + 1)

        # Scale factor between 0 and 1
        scale = xp.maximum(0, 1 - x)

        # Compute value delta
        value_delta = (self.max_value - self.base_value) * scale

        # Mode scaling
        if self.cycle_mode == "triangular":
            factor = 1.0
        elif self.cycle_mode == "triangular2":
            factor = 1 / (2.0 ** (cycle - 1))
        elif self.cycle_mode == "exp_range":
            factor = self.gamma ** iteration
        else:
            raise ValueError(f"Unknown mode: {self.cycle_mode}")

        # New value
        new_value = self.base_value + value_delta * factor
        super().set_new_value(new_value)