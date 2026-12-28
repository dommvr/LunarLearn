import math
from numbers import Real

from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import BaseLoss, CrossEntropy
from lunarlearn.core import Tensor, Parameter, ops


class CLIPImageEncoder(Module):
    """Project a backbone's (N, D) image features into the shared space.

    Args:
        backbone (Module): Returns one feature vector per image.
        emb_dim (int): Positive projection width, otherwise ValueError.
        normalize (bool): Divide each row by its L2 norm plus 1e-8 (default True).
    """

    def __init__(self,
                 backbone: Module,
                 emb_dim: int,
                 normalize: bool = True):
        super().__init__()
        self.backbone = backbone
        self.proj = Dense(emb_dim)
        self.normalize = normalize

    def forward(self, x: Tensor) -> Tensor:
        """Return (N, emb_dim) embeddings for a batch of N images."""
        feat = self.backbone(x)
        z = self.proj(feat)

        if self.normalize:
            z = ops.l2_normalize(z, axis=1)

        return z


class CLIPTextEncoder(Module):
    """Project a backbone's (N, D) text features into the shared space.

    Args:
        backbone (Module): Accepts inputs and a mask, returns one vector per text.
        emb_dim (int): Positive projection width, otherwise ValueError.
        normalize (bool): Divide each row by its L2 norm plus 1e-8 (default True).
    """

    def __init__(self,
                 backbone: Module,
                 emb_dim: int,
                 normalize: bool = True):
        super().__init__()
        self.backbone = backbone
        self.proj = Dense(emb_dim)
        self.normalize = normalize

    def forward(self, input_ids: Tensor, attn_mask: Tensor = None) -> Tensor:
        """Map (N, T) tokens and an optional backbone mask to (N, emb_dim)."""
        feat = self.backbone(input_ids, attn_mask)
        z = self.proj(feat)

        if self.normalize:
            z = ops.l2_normalize(z, axis=1)

        return z


class CLIP(Module):
    """Contrastive image-text model (Radford et al., 2021).

    Args:
        image_encoder, text_encoder (Module): Return normalized rows of width D.
        temp (float): Initial temperature (default 0.07). Learn its negative
            logarithm s and use min(exp(s), 100) to scale cosine similarities.

    Raises:
        ValueError: If temp is nonpositive or nonfinite.
    """

    def __init__(self,
                 image_encoder: Module,
                 text_encoder: Module,
                 temp: float = 0.07):
        super().__init__()
        if not isinstance(temp, Real) or not math.isfinite(temp) or temp <= 0:
            raise ValueError(f"temp must be positive and finite, got {temp!r}")
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder

        scale = backend.xp.array(-math.log(temp), dtype=backend.DTYPE)
        self.logit_scale = Parameter(scale, requires_grad=True)

    def encode_image(self, images: Tensor) -> Tensor:
        """Return (N, D) embeddings for N images."""
        return self.image_encoder(images)

    def encode_text(self,
                    input_ids: Tensor,
                    attn_mask: Tensor = None) -> Tensor:
        """Return (M, D) embeddings for M texts with an optional attention mask."""
        return self.text_encoder(input_ids, attn_mask)

    def forward(self,
                images: Tensor,
                input_ids: Tensor,
                attn_mask: Tensor = None):
        """Return both embeddings, image-to-text scores (N, M) and their transpose."""
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(input_ids, attn_mask)

        # Cap in log space so neither exp nor its gradient can overflow.
        logit_scale = ops.exp(ops.clip(self.logit_scale.to_compute(), None, math.log(100)))
        logit_per_image = logit_scale * ops.matmul(img_emb, txt_emb.T)
        logits_per_text = logit_per_image.T

        return img_emb, txt_emb, logit_per_image, logits_per_text
 

class CLIPLoss(BaseLoss):
    """Mean of the two retrieval cross-entropies (Radford et al., 2021)."""

    def __init__(self):
        super().__init__()
        self.ce = CrossEntropy(eps=0)

    def forward(self,
                logits_per_image: Tensor,
                logits_per_text: Tensor) -> Tensor:
        """Return a scalar for two (N, N) score matrices with diagonal matches.

        Raises ValueError for empty, nonsquare or mismatched score matrices.
        """
        shape = logits_per_image.shape
        if len(shape) != 2 or not shape[0] or shape[0] != shape[1] or logits_per_text.shape != shape:
            raise ValueError(f"Expected two nonempty (N, N) matrices, got {shape} and {logits_per_text.shape}")
        xp = backend.get_array_module(logits_per_image.data)
        B = logits_per_image.shape[0]
        labels = xp.arange(B, dtype=xp.int64)

        loss_i = self.ce(logits_per_image, labels)
        loss_t = self.ce(logits_per_text, labels)
        loss = 0.5 * (loss_i + loss_t)
        return loss
