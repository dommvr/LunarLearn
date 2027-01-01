"""Weight-only NF4 simulation for LunarLearn modules."""

from lunarlearn.nn.module import Module
from lunarlearn.quantization.quantization import quantization_autocast


class QuantizedModel(Module):
    """Run a model with NF4 compute weights and full-precision master parameters.

    Parameters
    ----------
    model : Module
        Wrapped model using Parameter.to_compute() for its weights.
    block_size : int, default 64
        Number of consecutive weight values sharing an E4M3FN scale.
    quantize : bool, default True
        Simulate NF4 in each forward. State and optimizer updates use the
        original parameters. The STE passes weight gradients unchanged.
    """

    def __init__(self, model, block_size: int = 64, quantize: bool = True):
        super().__init__()
        self.model = model
        self.block_size = block_size
        self.quantize = quantize

    def forward(self, *args, **kwargs):
        """Pass all inputs to the model and return its output with unchanged shapes.

        Raises ValueError for an invalid block size when quantization is enabled.
        """
        # Recompute after every load or optimizer step, including lazy weights.
        with quantization_autocast(block_size=self.block_size, enabled=self.quantize):
            return self.model(*args, **kwargs)
