from lunarlearn.nn.container import Sequential
from lunarlearn.nn.module import Module


class AuxiliaryClassifier(Module):
    """Compute weight * loss_fn(head(activations[level]), y).

    level is a layer name or integer position. head is a module or list
    of layers mapping a batch of features to predictions. It may also be a
    plain function, e.g. lambda x: layer(x), but Trainer does not see the
    parameters or schedulers of layers used inside it: it does not update,
    schedule or save them. Supply the same function and any weights it
    uses when resuming. Pass the layer itself to train and save it.
    loss_fn takes predictions and targets and returns a scalar Tensor.
    The float weight
    defaults to 1.0 and may be updated by scheduler (default None).
    Supply the same loss_fn when resuming. It is omitted from state_dict().
    """

    def __init__(self, level, head, loss_fn, weight=1.0, scheduler=None):
        super().__init__()
        self.level = level
        if isinstance(head, list):
            head = Sequential(*head)
        self.head = head
        self.loss_fn = loss_fn
        self.weight = float(weight)
        self.scheduler = scheduler
    
    def _named_state_items(self):
        # The caller supplies functions again when resuming training.
        for name, value in super()._named_state_items():
            if name == "loss_fn" or (name == "head" and not hasattr(value, "modules")):
                continue
            yield name, value

    def forward(self, activations, y):
        """Return the weighted scalar loss for a batch of targets y.

        Select features by name or position in a dict, or by list index.
        Other activation containers raise TypeError.
        """
        if isinstance(activations, dict):
            if isinstance(self.level, int):
                # allow numeric indexing into dict (convert to list)
                key = list(activations.keys())[self.level]
                act = activations[key]
            else:
                act = activations[self.level]
        elif isinstance(activations, list):
            act = activations[self.level]
        else:
            raise TypeError("activations must be a dict or list.")

        # Forward through head
        out = self.head(act)

        # Compute weighted loss
        loss = self.loss_fn(out, y)
        loss *= self.weight
        return loss