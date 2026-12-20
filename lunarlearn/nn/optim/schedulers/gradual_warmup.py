from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class GradualWarmup(BaseScheduler):
    """Interpolate to multiplier times the initial value using (i+1)/W.

    Trainer calls step(epoch) at the start of each epoch for ordinary
    schedules. With a metric scheduler, construction sets epoch zero's
    value. Trainer then calls step(loss) after each epoch to prepare the
    next one, using validation loss when available and training loss otherwise.
    In a manual loop, follow the same order. The first loss forwarded is
    from epoch W-1 at the peak, or epoch zero when W is zero.

    Args:
        target (object): Object holding the scheduled scalar.
        attr_name (str): Name of the scalar attribute.
        warmup_epochs (int): Nonnegative warmup length W.
        multiplier (float): Start from zero for 1.0 (default), otherwise
            start from the initial value.
        after_scheduler (BaseScheduler or None): Scheduler starting at its
            own index zero from the warmup peak. By default the peak is held.

    Raises:
        ValueError: If warmup_epochs is negative or multiplier is below one.
    """

    def __init__(self, target, attr_name: str, warmup_epochs, multiplier=1.0, after_scheduler=None):
        if not (warmup_epochs >= 0):
            raise ValueError(f"warmup_epochs must be at least 0, got {warmup_epochs}")
        if not (multiplier >= 1):
            raise ValueError(f"multiplier must be at least 1, got {multiplier}")
        super().__init__(target, attr_name, mode='epoch')
        self.warmup_epochs = warmup_epochs
        self.multiplier = multiplier
        self.after_scheduler = after_scheduler
        self.requires_metric = getattr(after_scheduler, "requires_metric", False) is True
        self.finished = False
        if self.requires_metric:
            self.set_new_value(self._warmup_value(0))

    def _warmup_value(self, epoch):
        if self.warmup_epochs == 0:
            return self.initial_value * self.multiplier
        progress = self._warmup_progress(epoch, self.warmup_epochs)
        start = 0.0 if self.multiplier == 1 else 1.0
        return self.initial_value * (start + (self.multiplier - start) * progress)

    def state_dict(self):
        """Return warmup state including the nested scheduler, if configured."""
        state = super().state_dict()
        if self.after_scheduler is not None:
            state["after_scheduler"] = self.after_scheduler.state_dict()
        if self.requires_metric:
            state["current_value"] = self.get_value()
            state["after_value"] = self.after_scheduler.get_value()
        return state

    def load_state_dict(self, state):
        """Restore both phases in place, keeping their configured targets."""
        state = state.copy()
        nested = state.pop("after_scheduler", None)
        current = state.pop("current_value", None)
        after_value = state.pop("after_value", None)
        super().load_state_dict(state)
        if nested is not None:
            if self.after_scheduler is None:
                raise ValueError("Nested state requires an after_scheduler, got None")
            self.after_scheduler.load_state_dict(nested)
            if after_value is not None:
                self.after_scheduler.set_new_value(after_value)
        if current is not None:
            self.set_new_value(current)

    def step(self, step=None):
        """Pass a scalar loss in metric mode, otherwise an optional epoch index."""
        epoch = super().step(None if self.requires_metric else step)
        base_value = self.initial_value

        if epoch < self.warmup_epochs:
            new_value = self._warmup_value(epoch)
        else:
            if self.after_scheduler is not None:
                if not self.finished:
                    peak = base_value * self.multiplier
                    self.after_scheduler.initial_value = peak
                    self.after_scheduler.set_new_value(peak)
                    self.finished = True
                self.after_scheduler.step(step if self.requires_metric else epoch - self.warmup_epochs)
                new_value = self.after_scheduler.get_value()
            else:
                new_value = base_value * self.multiplier

        super().set_new_value(new_value)
