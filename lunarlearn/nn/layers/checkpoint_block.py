import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor
from lunarlearn.core.tensor import checkpoint

class CheckpointBlock(BaseLayer):
    """
    Recompute a block during backward to save intermediate activation memory.

    Parameters
    ----------
    block : callable or list of layers
        Map an input tensor to an output tensor. Lists run sequentially.

    Notes
    -----
    On the first forward, a trainable layer without parameters or an output
    shape triggers one evaluation pass through the block. This initializes
    lazy weights before checkpointing, even in layers with children, so
    recomputation draws the same dropout masks. In training,
    BatchNorm updates its running statistics twice per step, once in forward
    and once during backward. Initialize weights hidden in closures yourself.

    An ``activity_regularizer`` on a layer inside the block is not supported
    until F8 (D-008, D-136): the block's forward runs without gradients, so
    such a layer raises ``NotImplementedError`` in training, and
    recomputation adds no penalty. Evaluation mode and ``no_grad()`` work. A
    penalty on the block itself is computed from its output outside the
    segment and works, for example
    ``CheckpointBlock(layers).activity_regularizer = Activity(1e-3)``.
    """
    def __init__(self, block):
        # Import here because loading the containers also loads the layers package.
        from lunarlearn.nn.container import Sequential

        super().__init__(trainable=True)  # params live inside block
        if isinstance(block, list):
            block = Sequential(*block)
        self.block = block
        self._first_forward = True

    def initialize(self, input_shape):
        """Delegate the non-batch shape to blocks with an initializer."""
        if hasattr(self.block, "initialize"):
            self.block.initialize(input_shape)
        self.output_shape = getattr(self.block, "output_shape", None)

    def forward(self, x: Tensor) -> Tensor:
        """Return the block output with the same shape as a direct call."""
        if self._first_forward:
            self._warm_up(x)
            self._first_forward = False
        return checkpoint(self.block, x)

    def _warm_up(self, x):
        layers = self.modules()[1:]
        if any(isinstance(layer, BaseLayer) and layer.trainable and
               layer.output_shape is None and not layer.parameters()
               for layer in layers):
            # Preserve mixed train/eval modes, including frozen BatchNorm layers.
            modes = [(layer, layer.training) for layer in layers]
            try:
                for layer in layers:
                    layer.training = False
                with backend.no_grad():
                    self.block(x)
            finally:
                for layer, training in modes:
                    layer.training = training
