from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.conv_nd import Conv2D
from lunarlearn.nn.layers.layernorm import LayerNorm
from lunarlearn.core import Tensor


class ConvPatchEmbedding(BaseLayer):
    """Project non-overlapping square patches to a sequence of embeddings.

    Parameters
    ----------
    patch_size : int, default=4
        Patch side p. Both image dimensions must be divisible by p.
    emb_dim : int, default=96
        Number of features per patch.
    norm : bool, default=True
        Apply layer normalization after projection.
    bias : bool, default=False
        Add a learnable offset per embedding feature before normalization.

    Raises
    ------
    ValueError
        If a patch would cover only part of an image window.
    """

    def __init__(self, patch_size: int = 4, emb_dim: int = 96, norm: bool = True, *, bias: bool = False):
        super().__init__(trainable=True)
        self.patch_size = patch_size
        self.emb_dim = emb_dim
        self.proj = Conv2D(emb_dim, kernel_size=patch_size, strides=patch_size, bias=bias)
        self.norm = LayerNorm() if norm else None

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, (H/p)*(W/p), emb_dim) in row-major order."""
        H, W = x.shape[-2:]
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"Image size {(H, W)} must be divisible by patch_size={self.patch_size}")
        x = self.proj(x)  # (B, emb_dim, H/p, W/p)
        out = x.flatten(2).transpose(0, 2, 1)  # (B, num_patches, emb_dim)
        if self.norm is not None:
            out = self.norm(out)
        self.output_shape = out.shape[1:]
        return out