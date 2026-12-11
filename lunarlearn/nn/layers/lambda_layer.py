import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor

DTYPE = backend.DTYPE
C_DTYPE = backend.C_DTYPE
MIXED_PRECISION = backend.MIXED_PRECISION

class LambdaLayer(BaseLayer):
    def __init__(self, fn):
        super().__init__(trainable=False)

        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        out = self.fn(x)

        return out