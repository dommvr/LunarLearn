from lunarlearn.nn.layers.batchnorm import BatchNorm


class BatchNorm1D(BatchNorm):
    """
    Normalize (N, C) or (N, C, L) inputs per channel, preserving shape.

    See BatchNorm for the formula and running statistics. Training requires
    more than one value per channel and raises ValueError otherwise.

    Parameters
    ----------
    momentum : float, optional
        Fraction of previous statistics retained, in (0, 1). Default is 0.9.
    epsilon : float, optional
        Positive constant added to the variance. Default is 1e-5.
    zero_init : bool, optional
        Initialize the scale to zero instead of one. Default is False.
    """
    def __init__(self, momentum=0.9, epsilon=1e-5, zero_init=False):
        super().__init__(ndim=1, momentum=momentum, epsilon=epsilon, zero_init=zero_init)
