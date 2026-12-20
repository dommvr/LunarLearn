from lunarlearn.nn.module import Module


class DeepSupervision(Module):
    """Combine auxiliary losses from intermediate activations.

    global_weight (float, default 1.0) scales the sum of weighted head
    losses. global_scheduler (optional, default None) can update it.
    """

    def __init__(self, global_weight=1.0, global_scheduler=None):
        super().__init__()
        self.classifiers = []
        self.global_weight = global_weight
        self.global_scheduler = global_scheduler

    def add(self, aux_classifier):
        """Append one AuxiliaryClassifier or a list of classifiers."""
        if isinstance(aux_classifier, list):
            self.classifiers.extend(aux_classifier)
        else:
            self.classifiers.append(aux_classifier)

    def forward(self, activations, y, return_each_loss=True):
        """Return the globally scaled scalar loss for a batch of targets y.

        activations is a list or dict of feature tensors. With return_each_loss
        (default True), also return a dict keyed by level before global scaling.
        """
        losses = {}
        total_loss = 0
        for clas in self.classifiers:
            loss = clas(activations, y)
            total_loss += loss

            if return_each_loss:
                losses[clas.level] = loss

        total_loss = total_loss * self.global_weight
        return (total_loss, losses) if return_each_loss else total_loss