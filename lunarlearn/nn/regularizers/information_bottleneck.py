from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.core import ops
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor.utils import ensure_tensor


def _promote_statistic(value):
    """Preserve higher precision and the gradient path to the encoder."""
    tensor = ensure_tensor(value)
    if tensor.dtype.itemsize < backend.xp.dtype(backend.DTYPE).itemsize:
        return tensor.astype(backend.DTYPE)
    return tensor


class InformationBottleneck(BaseRegularizer):
    """
    Variational Information Bottleneck (VIB) regularizer.
    Encourages compressed latent representations.

    Args:
        lam (float): KL penalty strength (default: 1e-4).
        combine_mode (str): Base regularizer mode (default: 'override').
            The model-level KL term is independent of local weight penalties.

    Calling the regularizer on a model returns a scalar Tensor with
    autocast suspended. Missing statistics raise ValueError.
    Set it with Trainer.regularization(), also as a term of a sum. As the
    regularizer of a layer or parameter it raises TypeError in Trainer.train.

    The model or layer must expose broadcastable tensors or parameters:
        mu: mean of latent distribution
        logvar: log-variance of latent distribution

    Loss = λ * KL(q(z|x) || N(0, I))
         = -0.5 * λ * Σ(1 + logvar - μ² - exp(logvar))
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def _misuse_message(self):
        """Explain why this term cannot act as the penalty of a layer or parameter."""
        return (
            f"{type(self).__name__} penalizes the latent statistics mu and logvar of the model, not weights. "
            "Use Trainer.regularization() instead of layer.regularizer or param.regularizer."
        )

    def _model_loss(self, model):
        """Return the scalar KL penalty or raise ValueError for missing latent statistics."""
        mu = getattr(model, "mu", None)
        logvar = getattr(model, "logvar", None)
        if mu is None or logvar is None:
            raise ValueError("InformationBottleneck requires both model.mu and model.logvar")
        return self.loss(mu, logvar)

    def loss(self, mu, logvar):
        """Return scalar KL for broadcastable Tensor or Parameter inputs.

        Autocast is suspended even for direct calls. Parameters use master
        weights. Lower-precision statistics are promoted to backend.DTYPE
        with gradients flowing back to the original encoder outputs.
        """
        mu = _promote_statistic(mu)
        logvar = _promote_statistic(logvar)
        kl = 0.5 * ops.sum(ops.power(mu, 2) + ops.exp(logvar) - logvar - 1)
        return self.lam * kl