import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.sgd_momentum import SGDMomentum
from lunarlearn.nn.optim.optimizers.shampoo import Shampoo
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler



class OneCycleLR(BaseScheduler):
    """Use two cosine phases with inverse momentum (momentum, beta or beta1).

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        max_value (float): Peak of the scheduled attribute.
        total_steps (int): Cycle length, ending at total_steps - 1.
        pct_start (float): Peak index is pct_start * total_steps - 1 (0.3).
        div_factor (float): Divide max_value by this for the start (25).
        final_div_factor (float): Divide the start by this for the end (1e4).
        max_momentum (float): Momentum at either end (0.95).
        min_momentum (float): Momentum at the peak (0.85).

    Raises:
        ValueError: If total_steps is below one or pct_start is outside [0, 1].
    """

    def __init__(
        self,
        target,
        attr_name: str,
        max_value,
        total_steps,
        pct_start=0.3,
        div_factor=25.0,
        final_div_factor=1e4,
        max_momentum=0.95,
        min_momentum=0.85,
    ):
        if not (total_steps >= 1):
            raise ValueError(f"total_steps must be at least 1, got {total_steps}")
        if not (0 <= pct_start <= 1):
            raise ValueError(f"pct_start must be in [0, 1], got {pct_start}")
        super().__init__(target, attr_name, mode="step")
        self.max_value = float(max_value)
        self.total_steps = int(total_steps)
        self.pct_start = float(pct_start)
        self.div_factor = float(div_factor)
        self.final_div_factor = float(final_div_factor)
        self.max_momentum = float(max_momentum)
        self.min_momentum = float(min_momentum)

        # Derived values
        self.initial_value = self.max_value / self.div_factor
        self.min_value = self.initial_value / self.final_div_factor

        super().set_new_value(self.initial_value)
        self._set_momentum(self.max_momentum)

    def _set_momentum(self, value):
        # Only these optimizers use beta for the first moment.
        names = ("beta",) if isinstance(self.target, (SGDMomentum, Shampoo)) else ("momentum", "beta1")
        for name in names:
            if hasattr(self.target, name) and name != self.attr_name:
                setattr(self.target, name, float(value))
                break

    def step(self, step=None):
        """Update in place at a zero-based step (int), advancing if omitted."""
        xp = backend.xp
        step = super().step(step)
        # Both phase endpoints are zero-based, including fractional peaks.
        peak = self.pct_start * self.total_steps - 1
        last = self.total_steps - 1
        index = min(step, last)
        if index <= peak:
            progress = index / peak if peak > 0 else 1.0
            weight = 0.5 * (1 - xp.cos(xp.pi * progress))
            low = self.initial_value
        else:
            progress = (index - peak) / (last - peak)
            weight = 0.5 * (1 + xp.cos(xp.pi * progress))
            low = self.min_value

        # The same cosine weight moves momentum in the opposite direction.
        super().set_new_value(low + (self.max_value - low) * weight)
        self._set_momentum(self.max_momentum - (self.max_momentum - self.min_momentum) * weight)
