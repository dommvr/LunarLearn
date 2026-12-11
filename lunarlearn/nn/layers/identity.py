from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor


class Identity(BaseLayer):
    def __init__(self):
        super().__init__(trainable=False)
    
    def forward(self, x: Tensor) -> Tensor:
        return x