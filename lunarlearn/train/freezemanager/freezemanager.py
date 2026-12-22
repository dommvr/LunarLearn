from lunarlearn.train.callbacks.callback import Callback


class FreezeManager(Callback):
    """Apply freeze policies at the start of each zero-based epoch.

    Freezing blocks optimizer updates and weight decay. Gradient tracking
    and training mode stay unchanged, so BatchNorm can still update its
    running statistics. Re-register the same policies when resuming training.

    Args:
        model (Module): Model whose named modules and parameters are targets.

    Example:
        fm = FreezeManager(trainer.model)
        fm.add("encoder", freeze_until=5)
        fm.add("head.b", freeze_from=10)
        trainer.register_callbacks([fm])
    """

    def __init__(self, model):
        self.model = model
        self.policies = []

    def add(self, target_name, freeze_until=None, unfreeze_at=None, freeze_from=None):
        """
        Register a policy. Policies apply in registration order.

        Args:
            target_name (str): Path from named_modules() or named_parameters(),
                including numeric indices such as "0.W". Use "" for the model.
            freeze_until (int, optional): Freeze before this epoch and unfreeze
                from this epoch onward. Defaults to None.
            unfreeze_at (int, optional): Unfreeze starting at this epoch. Defaults to None.
            freeze_from (int, optional): Freeze starting at this epoch. Defaults to None.
        """
        self.policies.append({
            "name": target_name,
            "freeze_until": freeze_until,
            "unfreeze_at": unfreeze_at,
            "freeze_from": freeze_from,
        })

    def _apply_freeze(self, target, freeze: bool):
        """Recursively freeze/unfreeze parameters in the target."""
        for p in target.parameters():
            p.frozen = freeze

    def on_epoch_start(self, trainer, **logs):
        """Apply policies before the first batch using the trainer's epoch index."""
        self.step(epoch=logs["epoch"])

    def step(self, epoch=None, batch=None):
        """Apply the registered policies for an epoch, also usable without Trainer.

        Args:
            epoch (int): Required zero-based epoch index.
            batch (int, optional): Unused. Policies operate on epochs only.

        Raises:
            TypeError: If epoch is omitted or None.
            KeyError: If a target is missing from the model.
        """
        if epoch is None:
            raise TypeError("FreezeManager.step requires a zero-based epoch index, got None.")

        # Rebuild once per epoch to include parameters initialized since registration.
        targets = dict(self.model.named_modules())
        targets.update(self.model.named_parameters())
        for pol in self.policies:
            name = pol["name"]
            if name not in targets:
                raise KeyError(f"Unknown freeze target {name!r}. Available targets: {list(targets)}")
            target = targets[name]

            if pol["freeze_until"] is not None and epoch < pol["freeze_until"]:
                self._apply_freeze(target, True)
            elif pol["unfreeze_at"] is not None and epoch >= pol["unfreeze_at"]:
                self._apply_freeze(target, False)
            elif pol["freeze_from"] is not None and epoch >= pol["freeze_from"]:
                self._apply_freeze(target, True)
            elif pol["freeze_until"] is not None:
                self._apply_freeze(target, False)
