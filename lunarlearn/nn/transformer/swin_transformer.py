from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.layers import BaseLayer, ConvPatchEmbedding, Dropout, PatchMerging, LayerNorm, Dense
from lunarlearn.nn.transformer.swin_block import SwinBlock
from lunarlearn.core import Tensor, ops


class SwinTransformer(BaseLayer):
    """Encode images with alternating regular and shifted window attention.

    Parameters
    ----------
    patch_size, embed_dim : int, defaults 4 and 96
        Initial patch side in pixels and token width.
    n_classes : int, default=1000
        Number of logits. Nonpositive values disable the head.
    depths, num_heads : sequences of int
        Blocks and heads per stage, defaulting to (2, 2, 6, 2) and (3, 6, 12, 24).
    window_size : int, default=7
        Window side in tokens. Each stage grid must fit whole windows.
    mlp_ratio : float, default=4.0
        Ratio of hidden to input width in each block's MLP.
    keep_prob : float, default=1.0
        Dropout retention probability after patch embedding.
    norm_layer : class or None, default=LayerNorm
        Block and final normalization. None keeps LayerNorm in the blocks
        and disables the final normalization.
    use_head : bool, default=True
        Project mean token features to class logits.
    patch_bias : bool, default=False
        Add a patch projection bias before normalization (Liu et al., 2021).

    Raises
    ------
    ValueError
        If either side of any stage grid is smaller than window_size
        or is not a multiple of it.

    Notes
    -----
    The patch grid is halved along both axes after each merge, rounding
    up. Following Liu et al. (2021) and the authors' implementation in
    microsoft/Swin-Transformer, alternating blocks shift by half a window
    only when both grid sides exceed the window side. All stages use the
    configured window size, including after a change in image resolution.
    """

    def __init__(self,
                 patch_size=4,
                 n_classes=1000,
                 embed_dim=96,
                 depths=(2, 2, 6, 2),
                 num_heads=(3, 6, 12, 24),
                 window_size=7,
                 mlp_ratio=4.0,
                 keep_prob=1.0,
                 norm_layer=LayerNorm,
                 use_head=True,
                 *, patch_bias=False):
        super().__init__(trainable=True)

        self.n_classes = n_classes
        self.num_layers = len(depths)
        self.depths = list(depths)
        self.num_heads = list(num_heads)
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio

        # Patch embedding
        self.patch_embed = ConvPatchEmbedding(patch_size=patch_size, emb_dim=embed_dim, bias=patch_bias)
        self.dropout = Dropout(keep_prob)
        self.layers = None

        self.norm = norm_layer() if norm_layer is not None else None
        self.norm_layer = norm_layer if norm_layer is not None else LayerNorm

        self.head = None
        if use_head and n_classes > 0:
            self.head = Dense(n_classes)
        
    def _patch_grid(self, input_shape):
        H, W = input_shape[-2:]
        p = self.patch_embed.patch_size
        return H // p, W // p

    def initialize(self, input_shape):
        """Build stages from image shape (B, C, H, W) before tokenization."""
        self.patches_resolution = self._patch_grid(input_shape)
        H, W = self.patches_resolution
        self.layers = ModuleList()
        for i in range(self.num_layers):
            dim = self.embed_dim * 2 ** i
            layer = ModuleList([SwinBlock(dim=dim,
                                          num_heads=self.num_heads[i],
                                          window_size=self.window_size,
                                          shift_size=0 if j % 2 == 0 else self.window_size // 2,
                                          norm_layer=self.norm_layer,
                                          mlp_ratio=self.mlp_ratio)
                                for j in range(self.depths[i])])
            self.layers.append(layer)

            if i < self.num_layers - 1:
                self.layers.append(PatchMerging((H, W), dim))
                H, W = (H + 1) // 2, (W + 1) // 2

    def forward(self, x: Tensor) -> Tensor:
        """Map (B, C, H, W) to (B, n_classes) or (B, final_width) without a head."""
        if self.layers is None:
            self.initialize(x.shape)
        else:
            self.patches_resolution = self._patch_grid(x.shape)
        
        x = self.patch_embed(x)
        x = self.dropout(x)

        H, W = self.patches_resolution
        for layer in self.layers:
            x = layer(x, H, W)
            if isinstance(layer, PatchMerging):
                H, W = (H + 1) // 2, (W + 1) // 2
        
        if self.norm is not None:
            x = self.norm(x)
        x = ops.mean(x, axis=1)  # (B, H * W, C) -> (B, C)

        if self.head is not None:
            x = self.head(x)
        return x
