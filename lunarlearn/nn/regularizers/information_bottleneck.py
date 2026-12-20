from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.core import ops


class InformationBottleneck(BaseRegularizer):
    """
    Variational Information Bottleneck (VIB) regularizer.
    Encourages compressed latent representations.

    Assumes the model (or a layer) exposes parameters:
        mu: mean of latent distribution
        logvar: log-variance of latent distribution

    Loss = λ * KL(q(z|x) || N(0, I))
         = -0.5 * λ * Σ(1 + logvar - μ² - exp(logvar))
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def __call__(self, model):
        """Return the scalar KL penalty or raise ValueError for missing latent statistics."""
        mu = getattr(model, "mu", None)
        logvar = getattr(model, "logvar", None)
        if mu is None or logvar is None:
            raise ValueError("InformationBottleneck requires both model.mu and model.logvar")
        return self.loss(mu, logvar)

    def loss(self, mu, logvar):
        """Sum the KL terms over broadcastable Tensor or Parameter inputs."""
        kl = 0.5 * ops.sum(ops.power(mu, 2) + ops.exp(logvar) - logvar - 1)
        return self.lam * kl