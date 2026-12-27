from numbers import Integral

from lunarlearn.nn import Module
from lunarlearn.nn.transformer import VisionTransformer
from lunarlearn.nn.layers import LayerNorm
from lunarlearn.core import Tensor


def _make_vit(*, img_size, n_classes, patch_size=16, d_model=768, n_heads=12, n_layers=12,
              ff_dim=None, ff_activation="gelu", norm_position="pre", use_output_head=True,
              bias=True, patch_bias=True, patch_norm=False, **kwargs):
    """Apply the shared ViT and DeiT defaults without changing VisionTransformer."""
    for name, value in (("img_size", img_size), ("patch_size", patch_size), ("d_model", d_model),
                        ("n_heads", n_heads), ("n_layers", n_layers)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if ff_dim is None:
        ff_dim = 4 * d_model
    elif isinstance(ff_dim, bool) or not isinstance(ff_dim, Integral) or ff_dim <= 0:
        raise ValueError(f"ff_dim must be a positive integer, got {ff_dim!r}")
    if img_size % patch_size and kwargs.get("pos_mode", "learnable") in ("learnable", "sinusoidal"):
        raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")
    if norm_position not in ("pre", "post"):
        raise ValueError(f"norm_position must be 'pre' or 'post', got {norm_position!r}")

    vit = VisionTransformer(img_size=img_size, patch_size=patch_size, n_classes=n_classes,
                            d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim,
                            ff_activation=ff_activation, norm_position=norm_position,
                            use_output_head=use_output_head, bias=bias, patch_bias=patch_bias,
                            patch_norm=patch_norm, **kwargs)
    if vit.dist_head is not None:
        # Both tokens use the same affine normalization before separate classifiers.
        vit.dist_head.set_submodule("0", vit.cls_head[0])
    return vit


def _vit_output(vit, x, training):
    """Average distilled predictions at inference (Touvron et al., 2021)."""
    cls, dist = vit(x)
    if dist is None:
        return cls
    return (cls, dist) if training else (cls + dist) * 0.5


class VIT_B16(Module):
    """ViT-B/16 image classifier (Dosovitskiy et al., 2021, equations 1-4).

    Project patches with a bias, prepend the class token and add positions.
    Each branch computes x + f(norm(x)). A final LayerNorm precedes the
    classifier. The default encoder has 12 heads, 12 blocks and width 768.

    Parameters
    ----------
    img_size, n_classes : int, defaults 224 and 1000
        Square input side in pixels and number of output scores.
    keep_prob : float, default=1.0
        Dropout retention probability in (0, 1].
    pos_mode : str, default="learnable"
        Position scheme. Absolute positions require the configured image size.
    norm, norm_position : class and str, defaults LayerNorm and "pre"
        Encoder normalization and its position ("pre" or "post").
    enc_share_weights : bool, default=False
        Reuse one encoder block across depth.
    use_output_head : bool, default=True
        Set to False to return token features without the classifier or final norm.
    distillation : bool, default=False
        Add the second token of DeiT (Touvron et al., 2021).
    ff_activation : str or callable, default="gelu"
        Feed-forward activation.
    **kwargs
        Further VisionTransformer options, including patch_size (16),
        ff_dim (four times the width), bias and patch_bias (True), patch_norm (False).

    Raises
    ------
    ValueError
        For invalid dimensions, grid, normalization position or dropout.
    NotImplementedError
        If pretrained=True is requested.
    """

    def __init__(self,
                 img_size=224,
                 n_classes=1000,
                 keep_prob=1.0,
                 pos_mode="learnable",
                 norm=LayerNorm,
                 norm_position="pre",
                 enc_share_weights=False,
                 use_output_head=True,
                 distillation=False,
                 ff_activation="gelu",
                 **kwargs):
        super().__init__()
        if kwargs.pop("pretrained", False):
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        self.vit = _make_vit(img_size=img_size, n_classes=n_classes, keep_prob=keep_prob,
                             pos_mode=pos_mode, norm=norm, norm_position=norm_position,
                             enc_share_weights=enc_share_weights, use_output_head=use_output_head,
                             distillation=distillation, ff_activation=ff_activation, **kwargs)
    
    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Map (N, C, H, W) to (N, classes) logits or (N, width) features.

        With distillation, return both token outputs in training and their
        average in evaluation. Invalid image grids raise ValueError.
        """
        return _vit_output(self.vit, x, self.training)
