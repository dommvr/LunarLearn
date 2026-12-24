class SchedulerManager:
    """Collect unique schedulers from an optional model, optimizer and supervision heads."""

    def __init__(self, model=None, optimizer=None, deep_supervision=None):
        self.schedulers = []
        self.model = model
        self.optimizer = optimizer
        self.deep_supervision = deep_supervision

    def register(self, scheduler):
        """Register a scheduler once by identity, ignoring absent schedulers."""
        if scheduler is not None and all(existing is not scheduler for existing in self.schedulers):
            self.schedulers.append(scheduler)

    def auto_register_layers(self):
        """Register schedulers attached to the model and its descendants."""
        for layer in self.model.modules():
            self.register(getattr(layer, "scheduler", None))

    def auto_register_layers_optim(self):
        """Register schedulers of module optimizers, when present."""
        for layer in self.model.modules():
            self.register(getattr(getattr(layer, "optimizer", None), "scheduler", None))

    def auto_register_optimizer(self):
        """Register the main optimizer's scheduler if present."""
        self.register(getattr(self.optimizer, "scheduler", None))

    def auto_register_deep_supervision(self):
        """Register schedulers of auxiliary classifiers and of the layers and parameters in their heads."""
        for classifier in self.deep_supervision.classifiers:
            self.register(getattr(classifier, "scheduler", None))
            # A head is a small model of its own, so collect its schedulers like those of the main model.
            head = SchedulerManager(getattr(classifier, "head", None))
            head.auto_register_all()
            for scheduler in head.schedulers:
                self.register(scheduler)

    def auto_register_params(self):
        """Register schedulers attached to individual parameters."""
        for param in self.model.parameters():
            self.register(getattr(param, "scheduler", None))

    def auto_register_params_optim(self):
        """Register schedulers of parameter optimizers, when present."""
        for param in self.model.parameters():
            self.register(getattr(getattr(param, "optimizer", None), "scheduler", None))

    def auto_register_all(self):
        """Discover schedulers from all configured sources."""
        if self.model is not None:
            self.auto_register_layers()
            self.auto_register_layers_optim()
            self.auto_register_params()
            self.auto_register_params_optim()
        if self.optimizer is not None:
            self.auto_register_optimizer()
        if self.deep_supervision is not None:
            self.auto_register_deep_supervision()

    def step(self, epoch=None, batch=None, metric=None):
        """Dispatch a zero-based epoch, global update index or end-of-epoch loss.

        Args:
            epoch (int or None): Epoch about to start.
            batch (int or None): Completed updates before the next group.
            metric (float or None): Validation or training loss after the epoch.
        """
        for sched in self.schedulers:
            if getattr(sched, "requires_metric", False) is True:
                if metric is not None:
                    sched.step(metric)
            elif epoch is not None and sched.mode == "epoch":
                sched.step(epoch)
            elif batch is not None and sched.mode in ("step", "batch"):
                sched.step(batch)
