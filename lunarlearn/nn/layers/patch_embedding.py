from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.layernorm import LayerNorm
from lunarlearn.core import Tensor

class PatchEmbedding(BaseLayer):
    """Project non-overlapping square patches to a sequence of embeddings.

    Parameters
    ----------
    patch_size : int, default=16
        Patch side p. Both image dimensions must be divisible by p.
    emb_dim : int, default=768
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

    def __init__(self, patch_size: int = 16, emb_dim: int = 768, norm: bool = True, *, bias: bool = False):
        super().__init__(trainable=True)
        self.patch_size = patch_size
        self.grid_h = None
        self.grid_w = None
        self.num_patches = None
        self.emb_dim = emb_dim
        self.projection = Dense(emb_dim, bias=bias)
        self.norm = LayerNorm() if norm else None

    def initialize(self, input_shape):
        """Compute the patch grid for (C, H, W) without changing weights."""
        _, H, W = input_shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"Image size {(H, W)} must be divisible by patch_size={self.patch_size}")
        self.grid_h = H // self.patch_size
        self.grid_w = W // self.patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.output_shape = (self.num_patches, self.emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, (H/p)*(W/p), emb_dim) in row-major order."""
        self.initialize(x.shape[1:])

        B, C, _, _ = x.shape
        x = x.reshape(B, C, self.grid_h, self.patch_size, self.grid_w, self.patch_size)
        x = x.transpose(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, self.num_patches, -1)
        out = self.projection(x)
        if self.norm is not None:
            out = self.norm(out)
        return out