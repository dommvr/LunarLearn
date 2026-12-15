import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class ClassEncoding(BaseLayer):
    """Prepend a learned class token to each sequence of shape (N, T, D).

    Parameters
    ----------
    distillation : bool, default=False
        Add a second learned token after the class token.
    """

    def __init__(self, distillation=False):
        super().__init__(trainable=True)
        self.distillation = distillation
        self.cls_token = None
        self.dist_token = None

    def initialize(self, input_shape):
        """Create shared tokens for an input shape (T, D)."""
        xp = backend.xp
        n_patches, d_model = input_shape
        cls_token = xp.random.randn(1, 1, d_model)
        self.cls_token = Parameter(cls_token, requires_grad=True)
        if self.distillation:
            dist_token = xp.random.randn(1, 1, d_model)
            self.dist_token = Parameter(dist_token, requires_grad=True)
        self.output_shape = (n_patches + 1 + (1 if self.distillation else 0), d_model)
        self._apply_param_settings()

    def forward(self, x: Tensor) -> Tensor:
        """Return (N, T + 1, D) or (N, T + 2, D) with distillation."""
        if self.cls_token is None:
            self.initialize(x.shape[1:])
        token_shape = (x.shape[0], 1, x.shape[-1])
        cls_token = self.cls_token.to_compute()
        tokens = cls_token.expand(token_shape)
        if self.dist_token is not None:
            dist_token = self.dist_token.to_compute()
            dist_tokens = dist_token.expand(token_shape)
            tokens = ops.concatenate([tokens, dist_tokens], axis=1)
        x = ops.concatenate([tokens, x], axis=1)
        self.output_shape = x.shape[1:]
        return x