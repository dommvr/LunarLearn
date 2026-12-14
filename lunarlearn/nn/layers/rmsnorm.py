import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class RMSNorm(BaseLayer):
    def __init__(self, normalize_shape, epsilon=1e-5):
        xp = backend.xp
        super().__init__(trainable=True)
        self.normalize_shape = normalize_shape # e.g. (C,) or (C, H, W)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)

    def initialize(self, input_shape):
        xp = backend.xp
        W = xp.ones(self.normalize_shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.output_shape = input_shape

    def forward(self, Z: Tensor) -> Tensor:
        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])

        W = self.W.to_compute()

        axes = tuple(range(1, Z.ndim))
        rms = ops.sqrt(ops.mean(Z * Z, axis=axes, keepdims=True))
        inv_denom = 1.0 / rms
        Z_norm = Z * inv_denom
        Z_out = W * Z_norm

        return Z_out
