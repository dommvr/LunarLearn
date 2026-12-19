import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers import BaseLayer, Dense
from lunarlearn.core import Tensor, Parameter, ops
from lunarlearn.nn.transformer.utils.positional_encoding import get_relative_position_index



class WindowAttention(BaseLayer):
    """Compute softmax(Q K^T / sqrt(head_dim) + relative_bias + mask) V.

    Parameters
    ----------
    dim : int
        Token width, divisible by num_heads.
    num_heads : int
        Number of parallel attention heads.
    window_size : int, default=7
        Side length of each square window in tokens.
    """

    def __init__(self, dim, num_heads, window_size=7):
        super().__init__(trainable=True)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5

        self.relative_bias_table = None
        self.coords = None

        self.qkv = Dense(dim * 3)
        self.proj = Dense(dim)

    def initialize(self, input_shape):
        """Create one bias per relative offset and head, preserving input shape."""
        xp = backend.xp
        p = 0.02 * xp.random.randn((2 * self.window_size - 1) ** 2, self.num_heads)
        self.relative_bias_table = Parameter(p, requires_grad=True)
        self.coords = get_relative_position_index(self.window_size, self.window_size)
        self.output_shape = input_shape
        self._apply_param_settings()

    def forward(self, x: Tensor, mask=None):
        """Map (B * windows, N, dim) to the same shape for N = window_size².

        The optional additive mask (windows, N, N) is shared by images and heads.
        """
        B_, N, C = x.shape

        if self.relative_bias_table is None:
            self.initialize(x.shape)

        relative_bias_table = self.relative_bias_table.to_compute()
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q *= self.scale
        attn = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2)))

        relative_bias = relative_bias_table[self.coords.reshape(-1)]  # Index flat
        relative_bias = relative_bias.reshape(self.window_size**2, self.window_size**2, -1)
        relative_bias = relative_bias.transpose(2, 0, 1)  # (nH, N, N)
        attn += relative_bias[None, :, :, :]

        if mask is not None:
            # Windows are consecutive within each image.
            windows = mask.shape[0]
            attn = attn.reshape(-1, windows, self.num_heads, N, N)
            attn = attn + mask[None, :, None, :, :]
            attn = attn.reshape(B_, self.num_heads, N, N)

        attn = ops.softmax(attn, axis=-1)
        x = ops.matmul(attn, v)
        x = ops.transpose(x, (0, 2, 1, 3)).reshape(B_, N, C)
        x = self.proj(x)
        return x
