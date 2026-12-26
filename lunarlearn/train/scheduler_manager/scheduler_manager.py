class SchedulerManager:
    """Collect unique schedulers from an optional model, optimizer and supervision heads.

    Attributes:
        schedulers (list): Schedulers in the order in which step() calls them. If
            several set the same attribute, the last one wins. Add a scheduler with
            register(). Removing it from the list cancels manual registration.
            Trainer restores owned schedulers at synchronization. To stop one,
            detach it from all owners as well.
    """

    def __init__(self, model=None, optimizer=None, deep_supervision=None):
        self.schedulers = []
        self._manual = []  # Added with register(), in this order.
        self.model = model
        self.optimizer = optimizer
        self.deep_supervision = deep_supervision

    def _add(self, scheduler):
        """List a scheduler once by identity, ignoring absent schedulers."""
        if scheduler is not None and all(existing is not scheduler for existing in self.schedulers):
            # A removed scheduler starts a new registration even before the next sync.
            self._manual = [item for item in self._manual if item is not scheduler]
            self.schedulers.append(scheduler)

    def register(self, scheduler):
        """Register a scheduler by hand, once by identity, ignoring absent schedulers.

        Trainer keeps it even if an optimizer, layer or parameter that also holds it
        drops it later. Schedulers found by the auto_register methods stay in Trainer
        only as long as their owners hold them.
        """
        self._add(scheduler)
        # Remember it also if discovery has already listed it, else it would vanish with its owner.
        if scheduler is not None and all(existing is not scheduler for existing in self._manual):
            self._manual.append(scheduler)

    def _set_owned(self, owned):
        """List the owners' current schedulers in the given order, then those registered by hand.

        Building the list anew makes the order independent of when this method ran before.
        """
        listed = {id(scheduler) for scheduler in self.schedulers}
        self._manual = [scheduler for scheduler in self._manual if id(scheduler) in listed]
        # Rebuilding is not a new registration. Keep manual entries even when owned.
        unique = {id(item): item for item in (*owned, *self._manual) if item is not None}
        self.schedulers = list(unique.values())

    def auto_register_layers(self):
        """Register schedulers attached to the model and its descendants."""
        for layer in self.model.modules():
            self._add(getattr(layer, "scheduler", None))

    def auto_register_layers_optim(self):
        """Register schedulers of module optimizers, when present."""
        for layer in self.model.modules():
            self._add(getattr(getattr(layer, "optimizer", None), "scheduler", None))

    def auto_register_optimizer(self):
        """Register the main optimizer's scheduler if present."""
        self._add(getattr(self.optimizer, "scheduler", None))

    def auto_register_deep_supervision(self):
        """Register schedulers of auxiliary classifiers and of the layers and parameters in their heads.

        A head without modules(), e.g. a plain function, does not expose its layers and is skipped.
        """
        for classifier in self.deep_supervision.classifiers:
            self._add(getattr(classifier, "scheduler", None))
            head = getattr(classifier, "head", None)
            if not hasattr(head, "modules"):
                continue
            # A head is a small model of its own, so collect its schedulers like those of the main model.
            manager = SchedulerManager(head)
            manager.auto_register_all()
            for scheduler in manager.schedulers:
                self._add(scheduler)

    def auto_register_params(self):
        """Register schedulers attached to individual parameters."""
        for param in self.model.parameters():
            self._add(getattr(param, "scheduler", None))

    def auto_register_params_optim(self):
        """Register schedulers of parameter optimizers, when present."""
        for param in self.model.parameters():
            self._add(getattr(getattr(param, "optimizer", None), "scheduler", None))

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
