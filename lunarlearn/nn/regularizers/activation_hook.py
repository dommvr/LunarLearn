from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer


class ActivationHook(ActivityRegularizer):
    """
    User-defined penalty on the output of a layer.

    Set it as ``layer.activity_regularizer``. In each training forward pass
    with gradients enabled the layer calls ``func(A)`` with its output A
    (after activation) and adds the returned scalar to the training loss
    (D-127). Use ops on A so that the penalty keeps its gradient.

    Args:
        func (callable): ``func(A) -> Tensor`` returning a scalar penalty.

    Example:
        >>> layer = Dense(16, activation="relu")
        >>> layer.activity_regularizer = ActivationHook(lambda A: 1e-4 * ops.mean(A ** 2))
    """
    def __init__(self, func):
        super().__init__()
        self.func = func

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return func(output), ignoring the remaining arguments of the layer call (D-136)."""
        return self.func(output)
