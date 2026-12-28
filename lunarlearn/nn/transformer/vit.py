from lunarlearn.nn.layers import BaseLayer, LayerNorm, PositionalEncoding, PatchEmbedding, Dense, ClassEncoding
from lunarlearn.nn.container import ModuleList, SharedBlock
from lunarlearn.nn.transformer.encoder_block import EncoderBlock
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention

class VisionTransformer(BaseLayer):
    """Encode images with a class token and optional distillation token.

    Parameters
    ----------
    img_size, patch_size : int, defaults 224 and 16
        Image and non-overlapping patch side lengths in pixels.
    n_classes, d_model, n_heads : int, defaults 1000, 768 and 12
        Class count, token width and attention head count.
    pos_mode : str, default="learnable"
        "learnable" and "sinusoidal" require img_size by img_size images.
        "none", "rotary", "alibi" and "relative" allow variable image
        dimensions divisible by patch_size.
    n_layers, ff_dim : int, defaults 12 and 3072
        Encoder depth and hidden feed-forward width.
    ff_activation : str, default="relu"
        Feed-forward activation.
    keep_prob : float, default=1
        Attention and feed-forward dropout retention probability.
    attention, norm : classes, defaults ScaledDotProductAttention and LayerNorm
        Attention kernel and normalization layer.
    norm_position : str, default="post"
        Apply normalization before ("pre") or after ("post") residuals.
    enc_share_weights, use_output_head : bool, default=False
        Reuse one encoder block across depth and optionally project to logits.
    res_scale : float, default=1.0
        Residual branch multiplier.
    distillation : bool, default=False
        Add a second token with its own optional classifier.
    bias : bool, default=False
        Add biases to all attention projections.
    patch_bias : bool, default=False
        Add a bias to the patch projection.
    patch_norm : bool, default=True
        Normalize each projected patch before adding special tokens.

    Raises
    ------
    ValueError
        If the image does not match the fixed position grid or cannot
        be divided into whole patches.

    Notes
    -----
    Dosovitskiy et al. (2021, section 3.2) interpolate learned positions
    on the 2D patch grid when changing resolution. This implementation
    keeps absolute position tables fixed because taking a prefix can
    assign patches to the wrong rows.
    """

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 n_classes=1000,
                 d_model=768,
                 n_heads=12,
                 pos_mode="learnable",
                 n_layers=12,
                 ff_dim=3072,
                 ff_activation="relu",
                 keep_prob=1,
                 attention=ScaledDotProductAttention,
                 norm=LayerNorm,
                 norm_position="post",
                 enc_share_weights=False,
                 use_output_head=False,
                 res_scale=1.0,
                 distillation=False,
                 *,
                 bias=False,
                 patch_bias=False,
                 patch_norm=True,
                 ):
        super().__init__(trainable=True)
        self.img_size = img_size
        self.pos_mode = pos_mode
        self.patch_emb = PatchEmbedding(patch_size=patch_size, emb_dim=d_model, norm=patch_norm, bias=patch_bias)
        grid_size = img_size // patch_size
        num_patches = grid_size ** 2
        self.cls_encoding = ClassEncoding(distillation=distillation)
        self.pos_encoding = PositionalEncoding(emb_dim=d_model,
                                               max_len=num_patches + 1 + (1 if distillation else 0),
                                               mode=pos_mode)
        if enc_share_weights:
            encoder = EncoderBlock(d_model=d_model,
                                   n_heads=n_heads,
                                   pos_mode=pos_mode,
                                   att_keep_prob=keep_prob,
                                   ff_layer1_nodes=ff_dim,
                                   ff_layer2_nodes=d_model,
                                   ff_activation=ff_activation,
                                   ff_keep_prob=keep_prob,
                                   attention=attention,
                                   norm=norm,
                                   norm_position=norm_position,
                                   res_scale=res_scale, bias=bias)
            self.encoder = ModuleList([SharedBlock(encoder) for _ in range(n_layers)])
        else:
            self.encoder = ModuleList([EncoderBlock(d_model=d_model,
                                                    n_heads=n_heads,
                                                    pos_mode=pos_mode,
                                                    att_keep_prob=keep_prob,
                                                    ff_layer1_nodes=ff_dim,
                                                    ff_layer2_nodes=d_model,
                                                    ff_activation=ff_activation,
                                                    ff_keep_prob=keep_prob,
                                                    attention=attention,
                                                    norm=norm,
                                                    norm_position=norm_position,
                                                    res_scale=res_scale, bias=bias) for _ in range(n_layers)])
        
        self.distillation = distillation
        self.use_output_head = use_output_head

        if use_output_head:
            self.cls_head = ModuleList([LayerNorm(), Dense(n_classes)])
            self.dist_head = ModuleList([LayerNorm(), Dense(n_classes)]) if distillation else None
        else:
            self.cls_head = None
            self.dist_head = None

    def forward(self, x):
        """Map (B, C, H, W) to class and distillation outputs (B, D).

        D is n_classes with heads and d_model otherwise. The second
        output is None when distillation is disabled.
        """
        if self.pos_mode in ("learnable", "sinusoidal"):
            h, w = x.shape[-2:]
            if (h, w) != (self.img_size, self.img_size):
                raise ValueError(f"Got image {h}x{w} for img_size={self.img_size} and pos_mode={self.pos_mode!r}. "
                                 f"Resize the image to {self.img_size}x{self.img_size} before patch embedding.")
        x = self.patch_emb(x)
        x = self.cls_encoding(x)
        x = self.pos_encoding(x)
        for layer in self.encoder:
            x, _ = layer(x)

        cls_out = x[:, 0]
        dist_out = x[:, 1] if self.distillation else None
        
        if self.use_output_head:
            cls_out = self.cls_head(cls_out)
            if self.dist_head is not None:
                dist_out = self.dist_head(dist_out)
                
        return (cls_out, dist_out) if self.distillation else (cls_out, None)
