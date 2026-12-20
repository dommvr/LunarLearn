from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler



class Noam(BaseScheduler):
    """Use factor * model_dim**(-0.5) * min(t**(-0.5), t/W**1.5) for t = i+1.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        model_dim (int): Transformer width.
        warmup_steps (int): Steps W to peak (4000).
        factor (float): Overall scale (1.0).

    Raises:
        ValueError: If warmup_steps is outside its valid range.
    """

    def __init__(self, target, attr_name: str, model_dim, warmup_steps=4000, factor=1.0):
        if not (int(warmup_steps) > 0):
            raise ValueError(f"warmup_steps must be positive, got {warmup_steps}")
        super().__init__(target, attr_name, mode="step")
        self.model_dim = float(model_dim)
        self.warmup_steps = int(warmup_steps)
        self.factor = float(factor)

    def step(self, step=None):
        """Update in place at a zero-based step (int), advancing if omitted."""
        t = super().step(step) + 1
        scale = self.model_dim ** -0.5
        new_value = self.factor * scale * min(t ** -0.5, t * self.warmup_steps ** -1.5)

        super().set_new_value(new_value)
