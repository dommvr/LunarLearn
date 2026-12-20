import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler



class NoamWarmCosine(BaseScheduler):
    """Warm up to factor / sqrt(model_dim * warmup_steps), then cosine decay.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        model_dim (int): Transformer width.
        warmup_steps (int): Steps to peak, counted from t = i+1 (4000).
        max_steps (int): First t at the minimum (100000).
        min_value (float): Final value (0.0).
        factor (float): Peak scale (1.0).

    Raises:
        ValueError: If warmup_steps is outside its valid range.
    """

    def __init__(self, target, attr_name: str, model_dim, warmup_steps=4000, max_steps=100000,
                 min_value=0.0, factor=1.0):
        if not (0 < int(warmup_steps) <= int(max_steps)):
            raise ValueError(f"warmup_steps must be in [1, {max_steps}], got {warmup_steps}")
        super().__init__(target, attr_name, mode="step")
        self.model_dim = float(model_dim)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.min_value = float(min_value)
        self.factor = float(factor)

    def step(self, step=None):
        """Update in place at a zero-based step (int), advancing if omitted."""
        xp = backend.xp
        step = super().step(step)

        peak = self.factor * (self.model_dim * self.warmup_steps) ** -0.5
        if step < self.warmup_steps:
            new_value = peak * self._warmup_progress(step, self.warmup_steps)
        else:
            progress = self._decay_progress(step + 1, self.warmup_steps, self.max_steps)
            factor = 0.5 * (1 + xp.cos(xp.pi * progress))
            new_value = self.min_value + (peak - self.min_value) * factor

        super().set_new_value(new_value)
