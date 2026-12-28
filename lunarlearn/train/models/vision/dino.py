import copy
import math
from functools import partial
from numbers import Real

from lunarlearn.core import Parameter, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Dense

from .vit_b16 import VIT_B16


class DINOHead(BaseLayer):
    """Project ViT features to prototypes as in Caron et al. (2021).

    Args:
        hidden_dim (int): Width of both GELU layers (default 2048).
        bottleneck_dim (int): Width of the unit embedding (default 256).
        out_dim (int): Number of prototypes (default 65536).
        norm_last (bool): Fix each prototype's scale at one (default True).
            False learns the scales, starting from one.

    Raises:
        ValueError: If any width is not a positive integer.
    """

    def __init__(self,
                 hidden_dim: int = 2048,
                 bottleneck_dim: int = 256,
                 out_dim: int = 65536,
                 norm_last: bool = True):
        super().__init__(trainable=True)
        self.head = ModuleList([Dense(hidden_dim, activation="gelu"),
                                Dense(hidden_dim, activation="gelu"),
                                Dense(bottleneck_dim)])
        self.dense = Dense(out_dim, bias=False, weight_norm=True)
        self.scale = None if norm_last else Parameter(backend.xp.ones((1, out_dim), dtype=backend.DTYPE))

    def forward(self, x):
        """Map (N, D) features to (N, out_dim) scaled cosine similarities."""
        x = ops.l2_normalize(self.head(x), axis=1)
        logits = self.dense(x)
        return logits if self.scale is None else logits * self.scale.to_compute()


def dino_loss(student_outs, teacher_outs):
    """Average cross-entropy over distinct views (Caron et al., 2021, Eq. 3).

    Args:
        student_outs (sequence of Tensor): Temperature-scaled (N, K) logits,
            global views first, then any local crops.
        teacher_outs (sequence of Tensor): Two centered, scaled (N, K) logits
            in the same global view order. Targets are stop-gradient.

    Returns:
        Tensor: Scalar mean over samples and the 2 * (views - 1) pairs.

    Raises:
        ValueError: If either branch lacks the two global views or the
            teacher also includes local views.
    """
    if len(teacher_outs) != 2 or len(student_outs) < 2:
        raise ValueError("DINO needs two global views in both branches and local views only in the student")
    with backend.no_grad():
        targets = [ops.softmax(t, axis=-1) for t in teacher_outs]
    # Each local crop sees both targets. Linearity in the target lets us
    # compute its log-softmax and dot product just once.
    local_target = targets[0] + targets[1] if len(student_outs) > 2 else None
    total = 0
    for i, student in enumerate(student_outs):
        target = targets[1 - i] if i < 2 else local_target
        log_probs = ops.log_softmax(student, axis=-1, epsilon=0)
        total = total - (target * log_probs).sum(axis=-1).mean()
    return total / (2 * (len(student_outs) - 1))


class DINO(Module):
    """Self-distillation with a momentum teacher (Caron et al., 2021).

    Args:
        d_model, n_heads, n_layers (int): ViT width, head count and depth.
        out_dim, hidden_dim, bottleneck_dim (int): Prototype count and MLP
            widths (defaults 65536, 2048 and 256).
        momentum (float): Teacher EMA coefficient (default 0.996).
        center_momentum (float): Center EMA coefficient (default 0.9).
        temperature (float): Student temperature (default 0.1).
        use_multi_crop (bool): Allow crops of different sizes (default False).
            Use rotary positions for variable patch grids in this mode,
            in place of interpolating learned positions. Requires even head width.
        pretrained (bool): Pretrained weights are unavailable (default False).
        img_size, patch_size (int): Image and patch sides (defaults 224 and 16).
        teacher_temperature (float): Fixed teacher temperature (default 0.04).

    Raises:
        ValueError: For invalid ViT or head sizes, nonpositive or nonfinite
            temperatures, or momentum outside [0, 1].
        NotImplementedError: If pretrained=True.
    """

    def __init__(self,
                 d_model: int,
                 n_heads: int,
                 n_layers: int,
                 out_dim: int = 65536,
                 hidden_dim: int = 2048,
                 bottleneck_dim: int = 256,
                 momentum: float = 0.996,
                 center_momentum: float = 0.9,
                 temperature: float = 0.1,
                 use_multi_crop: bool = False,
                 pretrained: bool = False,
                 *,
                 img_size: int = 224,
                 patch_size: int = 16,
                 teacher_temperature: float = 0.04):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        super().__init__()
        for name, value in (("momentum", momentum), ("center_momentum", center_momentum)):
            if not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        for name, value in (("temperature", temperature), ("teacher_temperature", teacher_temperature)):
            if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")

        self.backbone = VIT_B16(img_size=img_size, patch_size=patch_size, d_model=d_model,
                                n_heads=n_heads, n_layers=n_layers, use_output_head=False,
                                pos_mode="rotary" if use_multi_crop else "learnable")
        if use_multi_crop and (d_model // n_heads) % 2:
            raise ValueError(f"Multi-crop rotary positions need an even head width, got {d_model // n_heads}")
        self.student_head = DINOHead(hidden_dim, bottleneck_dim, out_dim)
        self.teacher_backbone = None
        self.teacher_head = None
        self.momentum = momentum
        self.center_momentum = center_momentum
        self.temperature = temperature
        self.teacher_temperature = teacher_temperature
        self.use_multi_crop = use_multi_crop
        self.center = ops.zeros((1, out_dim))

    def _plan_load(self, plan, state, prefix):
        # A saved teacher can differ from the student. Restore each lazy
        # branch separately and attach it only after successful validation.
        current = dict(self._named_state_items())
        for name, student in (("teacher_backbone", self.backbone), ("teacher_head", self.student_head)):
            if current[name] is None and state.get(name) is not None:
                current[name] = copy.deepcopy(student)
                plan.writes.append(partial(setattr, self, name, current[name]))
        plan.fields(self, current, state, prefix)

    def train(self):
        """Train the student while keeping the teacher in evaluation mode."""
        super().train()
        if self.teacher_backbone is not None:
            self.teacher_backbone.eval()
            self.teacher_head.eval()

    @backend.no_grad()
    def update_teacher(self):
        """Apply teacher = m * teacher + (1 - m) * student after an optimizer step.

        Raises RuntimeError before the first forward pass initializes both networks.
        """
        if self.teacher_backbone is None or self.teacher_head.dense.W is None:
            raise RuntimeError("Run one forward pass before calling update_teacher()")
        for student, teacher in ((self.backbone, self.teacher_backbone), (self.student_head, self.teacher_head)):
            for s, t in zip(student.parameters(), teacher.parameters(), strict=True):
                t.data[...] = self.momentum * t.data + (1 - self.momentum) * s.data

    @backend.no_grad()
    def update_center(self, teacher_out):
        """Blend the mean of raw (N, K) teacher logits into the (1, K) center."""
        batch_center = ops.mean(teacher_out, axis=0, keepdims=True)
        self.center = self.center_momentum * self.center + (1 - self.center_momentum) * batch_center

    def forward(self, views):
        """Return lists of scaled (N, K) student and teacher logits for dino_loss.

        Pass a sequence of (N, C, H, W) tensors, global crops first. A single
        tensor also works for feature inspection. Only the first two views
        reach the teacher. Training updates the center once from raw teacher
        logits after using the previous center. Empty input and invalid image
        grids raise ValueError.
        """
        if not isinstance(views, (list, tuple)):
            views = [views]
        if not views:
            raise ValueError("DINO needs at least one view")
        student_outs = [self.student_head(self.backbone(x)) / self.temperature for x in views]
        with backend.no_grad():
            if self.teacher_backbone is None:
                # Copy only after the student has allocated all lazy weights.
                self.teacher_backbone = copy.deepcopy(self.backbone)
                self.teacher_head = copy.deepcopy(self.student_head)
                for branch in (self.teacher_backbone, self.teacher_head):
                    branch.eval()
                    branch.freeze()
            global_views = views[:2]
            raw = [self.teacher_head(self.teacher_backbone(x)) for x in global_views]
            teacher_outs = [(t - self.center) / self.teacher_temperature for t in raw]
            if self.training:
                self.update_center(ops.concatenate(raw, axis=0))
        return student_outs, teacher_outs


class DINO_VIT_Tiny(DINO):
    """DINO with a Tiny ViT. pretrained=True raises NotImplementedError."""

    def __init__(self, pretrained=False):
        super().__init__(d_model=192,
                         n_heads=3,
                         n_layers=12,
                         pretrained=pretrained)


class DINO_VIT_Small(DINO):
    """DINO with a Small ViT. pretrained=True raises NotImplementedError."""

    def __init__(self, pretrained=False):
        super().__init__(d_model=384,
                         n_heads=6,
                         n_layers=12,
                         pretrained=pretrained)


class DINO_VIT_Base(DINO):
    """DINO with a Base ViT. pretrained=True raises NotImplementedError."""

    def __init__(self, pretrained=False):
        super().__init__(d_model=768,
                         n_heads=12,
                         n_layers=12,
                         pretrained=pretrained)
