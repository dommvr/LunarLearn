from lunarlearn.nn.loss import BaseLoss
from lunarlearn.amp.amp import dispatch_amp
from lunarlearn.nn.gans.utils import vanilla, lsgan, hinge, wasserstein

MODES = {
    "vanilla": vanilla,
    "lsgan": lsgan,
    "hinge": hinge,
    "wasserstein": wasserstein
}


class GANLoss(BaseLoss):
    """Compute discriminator and generator losses from real and fake scores.

    Each term below is averaged over its scores r (real) or f (fake).
    Vanilla uses softplus(-r) + softplus(f) for D and softplus(-f) for G.
    LSGAN uses (r - 1)**2 + f**2 for D and (f - 1)**2 for G.
    Hinge uses relu(1 - r) + relu(1 + f) for D and -f for G.
    Wasserstein uses f - r for D and -f for G.

    Args:
        mode (str, optional): "vanilla" (default), "lsgan", "hinge" or "wasserstein".

    Raises:
        ValueError: If mode is unsupported.
    """

    def __init__(self, mode="vanilla"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported loss mode '{mode}'. "
                             f"Available: {list(MODES.keys())}")
        else:
            self.loss_fn = MODES[mode]

        self.mode = mode

    def forward(self, d_real, d_fake):
        """Evaluate both objectives.

        Args:
            d_real (Tensor or None): Real scores of shape (N, ...) or None
                when only the generator loss is needed.
            d_fake (Tensor): Fake scores of shape (M, ...).

        Returns:
            tuple: Scalar discriminator and generator losses, in that order.
            With no real scores, the first entry omits the real term in
            vanilla, LSGAN and hinge, and is the integer zero in Wasserstein.
        """
        # Keep the entire objective in master precision, including the final sum.
        return dispatch_amp("gan_loss", self.loss_fn, d_real, d_fake)