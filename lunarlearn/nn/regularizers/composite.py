from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.nn.regularizers.information_bottleneck import InformationBottleneck
from lunarlearn.core import Tensor


class CompositeRegularizer(BaseRegularizer):
    """
    Combines multiple regularizers into a single one.
    The global penalty sums component loss(param) values. Only the composite's
    combine_mode ('override' by default or 'additive') controls how local
    penalties apply, once per parameter. Component modes are ignored.
    InformationBottleneck needs a pair of latent statistics, so it contributes
    once per model, outside the per-weight sum. In Trainer, batch penalties
    also contribute once, independently of local weight overrides. Trainer
    handles a single batch penalty like a sum with one term.

    Args:
        regularizers (iterable): Weight penalties, constraints, KL or batch terms.
        combine_mode (str): 'override' (default) or 'additive' for local penalties.

    Example:
        reg = L1(1e-4) + L2(1e-4)
        loss += reg(model)
    """
    def __init__(self, regularizers, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.regularizers = []

        # Flatten nested composites
        for r in regularizers:
            if isinstance(r, CompositeRegularizer):
                self.regularizers.extend(r.regularizers)
            else:
                self.regularizers.append(r)

    @property
    def needs_batch(self):
        """Whether a component requires the current training batch."""
        return any(getattr(r, "needs_batch", False) for r in self.regularizers)

    @property
    def needs_input_grad(self):
        """Whether the forward must track a private copy of the input."""
        return any(getattr(r, "needs_input_grad", False) for r in self.regularizers)

    @property
    def _batch_penalty_name(self):
        """Name the first component that cannot act as a weight penalty."""
        return next(r._batch_penalty_name for r in self.regularizers if getattr(r, "needs_batch", False))

    def batch_loss(self, model, X, y, preds, loss_fn):
        """Sum scalar penalties on the main batch (X, y) and predictions preds.

        Use the composite's local override policy once for the ordinary
        terms and pass the same forward graph to every batch term.
        """
        ordinary = [r for r in self.regularizers if not getattr(r, "needs_batch", False)]
        total = CompositeRegularizer(ordinary, self.combine_mode)(model)
        for r in self.regularizers:
            if getattr(r, "needs_batch", False):
                total = total + r.batch_loss(model, X, y, preds, loss_fn)
        return total

    def _model_loss(self, model):
        """Combine weight penalties with the KL terms for the model's latent pair."""
        if self.needs_batch:
            raise TypeError(f"{self._batch_penalty_name} needs a batch. Use Trainer.regularization().")
        total = super()._model_loss(model)
        for regularizer in self.regularizers:
            if isinstance(regularizer, InformationBottleneck):
                total = total + regularizer._model_loss(model)
        return total

    def loss(self, param):
        """Return a scalar sum for param, excluding model-level KL terms.

        Use master weights even when called directly inside autocast.
        """
        total_loss = None

        for r in self.regularizers:
            if isinstance(r, InformationBottleneck):
                continue
            reg_loss = r.loss(param)
            if total_loss is None:
                total_loss = reg_loss
            else:
                total_loss += reg_loss

        if total_loss is None:
            return Tensor(0.0)
        return total_loss

    def project(self, param):
        """Apply component constraints to the same weight in declaration order."""
        for regularizer in self.regularizers:
            project = getattr(regularizer, "project", None)
            if project is not None:
                project(param)
