from math import isfinite
from numbers import Integral, Real

from lunarlearn.nn import Module
from lunarlearn.nn.layers import LayerNorm
from lunarlearn.nn.transformer import SwinTransformer
from lunarlearn.core import Tensor


class Swin(Module):
    """Hierarchical window transformer (Liu et al., 2021, sections 3.1-3.2).

    Project patches with a bias and normalize. Stage i (starting at zero)
    uses width embed_dim * 2**i. Blocks alternate regular and shifted windows.
    Global average pooling precedes the optional linear classifier.

    Parameters
    ----------
    patch_size, n_classes, embed_dim : int, defaults 4, 1000 and 96
        Patch side in pixels, class count and initial width. A nonpositive
        class count disables the classifier.
    depths, num_heads : sequences of int
        Blocks and heads by stage, defaulting to (2, 2, 6, 2) and (3, 6, 12, 24).
    window_size : int, default=7
        Window side in tokens. Images must tile whole windows at every stage.
    mlp_ratio : float, default=4.0
        Feed-forward hidden width relative to the stage width.
    keep_prob : float, default=1.0
        Patch dropout retention probability in (0, 1].
    norm_layer : class or None, default=LayerNorm
        Block and final normalization. None omits only the final norm.
    use_head : bool, default=True
        Project pooled features to class logits.
    pretrained : bool, default=False
        True raises NotImplementedError because weights are unavailable.

    Raises
    ------
    ValueError
        For invalid dimensions, stage configuration or retention probability.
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
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        super().__init__()
        for name, value in (("patch_size", patch_size), ("embed_dim", embed_dim), ("window_size", window_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if len(depths) == 0 or len(depths) != len(num_heads):
            raise ValueError(f"Provide one num_heads entry per stage, got depths={depths}, num_heads={num_heads}")
        for i, (depth, heads) in enumerate(zip(depths, num_heads, strict=True)):
            width = embed_dim * 2**i
            if isinstance(depth, bool) or not isinstance(depth, Integral) or depth <= 0:
                raise ValueError(f"depths[{i}] must be a positive integer, got {depth!r}")
            if isinstance(heads, bool) or not isinstance(heads, Integral) or heads <= 0 or width % heads:
                raise ValueError(f"num_heads[{i}] must be positive and divide {width}, got {heads!r}")
        if (isinstance(mlp_ratio, bool) or not isinstance(mlp_ratio, Real)
                or not isfinite(mlp_ratio) or embed_dim * mlp_ratio < 1):
            raise ValueError(f"mlp_ratio must give at least one hidden unit, got {mlp_ratio!r}")

        self.swin = SwinTransformer(patch_size,
                                    n_classes,
                                    embed_dim,
                                    depths,
                                    num_heads,
                                    window_size,
                                    mlp_ratio,
                                    keep_prob,
                                    norm_layer,
                                    use_head,
                                    patch_bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, n_classes) or (N, final_width) without a head.

        Raise ValueError unless both sides are positive multiples of
        patch_size * window_size * 2**(len(depths) - 1).
        """
        return self.swin(x)
    

class SwinTiny(Swin):
    """Swin-Tiny with depths (2, 2, 6, 2) and width 96. See Swin for options and shapes."""

    def __init__(self, patch_size=4, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         embed_dim=96,
                         depths=(2, 2, 6, 2),
                         num_heads=(3, 6, 12, 24),
                         window_size=7,
                         pretrained=pretrained,
                         **kwargs)
        

class SwinSmall(Swin):
    """Swin-Small with depths (2, 2, 18, 2) and width 96. See Swin for options and shapes."""

    def __init__(self, patch_size=4, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         embed_dim=96,
                         depths=(2, 2, 18, 2),
                         num_heads=(3, 6, 12, 24),
                         window_size=7,
                         pretrained=pretrained,
                         **kwargs)
        

class SwinBase(Swin):
    """Swin-Base with depths (2, 2, 18, 2) and width 128. See Swin for options and shapes."""

    def __init__(self, patch_size=4, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         embed_dim=128,
                         depths=(2, 2, 18, 2),
                         num_heads=(4, 8, 16, 32),
                         window_size=7,
                         pretrained=pretrained,
                         **kwargs)
