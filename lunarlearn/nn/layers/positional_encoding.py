import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter


class PositionalEncoding(BaseLayer):
    """Add positions to a tensor of shape (N, T, emb_dim).

    Parameters
    ----------
    emb_dim, max_len : int
        Feature width and maximum length of the position table.
    mode : str, default="sinusoidal"
        Use sine and cosine at angles t / 10000**(2*i/emb_dim) for pair i,
        or "learnable" for a trained table. "rotary", "alibi", "relative"
        and "none" leave the input unchanged.

    Raises
    ------
    ValueError
        For an unknown mode or a sequence longer than the selected table.
    """

    def __init__(self, emb_dim, max_len, mode="sinusoidal"):
        super().__init__(trainable=True if mode == "learnable" else False)
        self.P = None
        self.emb_dim = emb_dim
        self.max_len = max_len
        self.mode = mode

        modes = ["sinusoidal", "learnable", "rotary", "alibi", "relative", "none"]
        if mode not in modes:
            raise ValueError(f"mode must be one of {modes}, got {mode!r}")

    def initialize(self, input_shape):
        """Allocate a position table for learnable encodings only."""
        xp = backend.xp
        if self.mode == "learnable":
            scale = 1 / xp.sqrt(self.emb_dim)
            P = xp.random.randn(self.max_len, self.emb_dim) * scale
            self.P = Parameter(P, requires_grad=True)
        self.output_shape = input_shape
        self._apply_param_settings()

    def _get_angles(self):
        xp = backend.xp
        pos = xp.arange(self.max_len)[:, xp.newaxis]
        i = xp.arange(self.emb_dim)[xp.newaxis, :]
        angles = pos / (10000.0 ** (2 * (i // 2) / self.emb_dim))
        return angles
    
    def forward(self, x: Tensor) -> Tensor:
        """Return a tensor of the same shape with the selected encoding."""
        xp = backend.xp
        if self.output_shape is None:
            self.initialize(x.shape[1:])

        seq_len = x.shape[1]
        if self.mode in ("sinusoidal", "learnable") and seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")
        self.output_shape = x.shape[1:]

        if self.mode == "sinusoidal":
            angle_rads = self._get_angles()
            angle_rads[:, 0::2] = xp.sin(angle_rads[:, 0::2])
            angle_rads[:, 1::2] = xp.cos(angle_rads[:, 1::2])
            # Keep angle precision until the addition, without promoting x.
            pos_encoding = angle_rads[xp.newaxis, :seq_len, :].astype(x.dtype, copy=False)
        elif self.mode == "learnable":
            P = self.P.to_compute()
            pos_encoding = P[:seq_len][xp.newaxis, :, :]
        else:
            pos_encoding = None

        if pos_encoding is not None:
            x += pos_encoding
        
        return x
