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
    once per model, outside the per-weight sum.

    Args:
        regularizers (iterable): Weight penalties, constraints or KL terms.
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

    def _model_loss(self, model):
        """Combine weight penalties with the KL terms for the model's latent pair."""
        total = super()._model_loss(model)
        for regularizer in self.regularizers:
            if isinstance(regularizer, InformationBottleneck):
                total = total + regularizer._model_loss(model)
        return total

    def loss(self, param):
        """Return a scalar sum for param, excluding model-level KL terms.

        Direct calls inherit autocast. Use regularizer(model) for master precision.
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
