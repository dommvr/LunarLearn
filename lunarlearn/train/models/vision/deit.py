from lunarlearn.nn import Module
from lunarlearn.train.models.vision.vit_b16 import _make_vit, _vit_output


class DeiT(Module):
    """Data-efficient image transformer (Touvron et al., 2021).

    Like ViT, each branch computes x + f(norm(x)). With distillation the
    class and distillation tokens share the final norm. Their classifiers
    are independent and inference returns (class_logits + dist_logits) / 2.

    Parameters
    ----------
    img_size, patch_size : int, defaults 224 and 16
        Square image and patch sides in pixels.
    n_classes, d_model : int, defaults 1000 and 768
        Number of classes and token width.
    n_heads, n_layers : int, default=12
        Attention heads per block and number of blocks.
    ff_dim : int or None, default=None
        GELU hidden width. None uses four times d_model.
    distillation : bool, default=False
        Add a second token and classifier for teacher supervision.
    pretrained : bool, default=False
        True raises NotImplementedError because weights are unavailable.
    **kwargs
        VisionTransformer options. Defaults include pre-normalization,
        biased attention and patch projections, and no patch normalization.

    Raises
    ------
    ValueError
        For invalid dimensions, grid, normalization position or dropout.
    """

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 n_classes=1000,
                 d_model=768,
                 n_heads=12,
                 n_layers=12,
                 ff_dim=None,
                 distillation=False,
                 pretrained=False,
                 **kwargs):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        super().__init__()
        self.vit = _make_vit(img_size=img_size, patch_size=patch_size, n_classes=n_classes,
                             d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim,
                             distillation=distillation, **kwargs)

    def forward(self, x):
        """Map (N, C, H, W) to (N, n_classes) logits.

        Distilled models return a pair during training and the mean during
        evaluation. Invalid image grids raise ValueError.
        """
        return _vit_output(self.vit, x, self.training)
    

class DeiTTiny(DeiT):
    """DeiT-Tiny with 192 features and 3 heads. See DeiT for options and shapes."""

    def __init__(self, patch_size=16, n_classes=1000, distillation=False, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         n_classes=n_classes,
                         d_model=kwargs.pop("d_model", 192),
                         n_heads=kwargs.pop("n_heads", 3),
                         distillation=distillation,
                         pretrained=pretrained,
                         **kwargs)
        

class DeiTSmall(DeiT):
    """DeiT-Small with 384 features and 6 heads. See DeiT for options and shapes."""

    def __init__(self, patch_size=16, n_classes=1000, distillation=False, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         n_classes=n_classes,
                         d_model=kwargs.pop("d_model", 384),
                         n_heads=kwargs.pop("n_heads", 6),
                         distillation=distillation,
                         pretrained=pretrained,
                         **kwargs)
        

class DeiTBase(DeiT):
    """DeiT-Base with 768 features and 12 heads, distilled by default. See DeiT for options and shapes."""

    def __init__(self, patch_size=16, n_classes=1000, distillation=True, pretrained=False, **kwargs):
        super().__init__(patch_size=patch_size,
                         n_classes=n_classes,
                         d_model=kwargs.pop("d_model", 768),
                         n_heads=kwargs.pop("n_heads", 12),
                         distillation=distillation,
                         pretrained=pretrained,
                         **kwargs)
        

# Training loop
"""
teacher = RegNetY16GF(n_classes=1000)
teacher.eval()  # No gradients

# Student
student = DeiTBase(distillation=True)

optimizer = AdamW(student.parameters(), lr=5e-4)

for x, y in train_loader:
    student_logits_cls, student_logits_dist = student(x)

    with no_grad():
        teacher_logits = teacher(x)  # (B, 1000)

    # Soft labels
    teacher_probs = ops.softmax(teacher_logits / 4.0, axis=-1)  # T=4

    loss_cls = cross_entropy(student_logits_cls, y)
    loss_dist = soft_cross_entropy(student_logits_dist, teacher_probs)
    loss = 0.5 * loss_cls + 0.5 * loss_dist

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
"""
