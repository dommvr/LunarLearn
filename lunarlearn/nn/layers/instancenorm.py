import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class InstanceNorm(BaseLayer):
    def __init__(self, ndim, epsilon=1e-5):
        xp = backend.xp
        super().__init__(trainable=True)
        self.ndim = ndim
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)

    def initialize(self, input_shape):
        xp = backend.xp
        n_C= input_shape[1]
        shape = (1, n_C, *([1] * self.ndim))
        
        W = xp.ones(shape, dtype=backend.DTYPE)
        b = xp.zeros(shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.b = Parameter(b, requires_grad=True)
        self.output_shape = input_shape

    def _axis(self):
        return tuple(range(2, 2 + self.ndim))
    
    def forward(self, Z: Tensor) -> Tensor:
        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])

        W = self.W.to_compute()
        b = self.b.to_compute()

        axis = self._axis()
        mean = ops.mean(Z, axis=axis, keepdims=True)
        var = ops.var(Z, axis=axis, keepdims=True)
        denom = ops.sqrt(var + self.epsilon)
        inv_denom = 1.0 / denom
        Z_norm = (Z - mean) * inv_denom
        Z_out = W * Z_norm + b

        return Z_out