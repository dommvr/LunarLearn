from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer


class Contractive(ActivityRegularizer):
    """
    Contractive penalty, as in contractive autoencoders. Frozen until F8 (D-008).

    The penalty is lam * ||dA/dx||_F², the squared Frobenius norm of the
    Jacobian of the layer output A with respect to its input x. Training
    with it needs the gradient of a gradient, which the autograd engine does
    not support yet (K-014). As ``layer.activity_regularizer`` it therefore
    raises NotImplementedError in every training forward pass. Evaluation
    and no_grad() compute no activity penalty, so they still work.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        combine_mode (str): Kept for a common interface with weight
            penalties: 'override' (default) or 'additive'.
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def activity_loss(self, output, inputs, layer):
        """Raise NotImplementedError: the Jacobian penalty needs second-order derivatives."""
        raise NotImplementedError(
            "Contractive needs the Jacobian dA/dx inside the loss, which requires "
            "second-order derivatives. They are not supported until F8 (D-008, K-014)."
        )
