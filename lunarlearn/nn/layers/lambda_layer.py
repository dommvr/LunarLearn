from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor


class LambdaLayer(BaseLayer):
    def __init__(self, fn):
        super().__init__(trainable=False)

        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        out = self.fn(x)

        return out