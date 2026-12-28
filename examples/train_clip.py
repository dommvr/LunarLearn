"""Train small ViT and BERT encoders to match images and captions offline.

    python examples/train_clip.py --epochs 5
    python examples/train_clip.py --device gpu
"""

import argparse

from lunarlearn.core import Tensor, set_seed, use_cpu, use_gpu
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic import make_shapes_caption
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.models.hybrid import CLIP, CLIPImageEncoder, CLIPLoss, CLIPTextEncoder
from lunarlearn.train.models.nlp import BERT
from lunarlearn.train.models.vision import VIT_B16


class VIT_B16_Encoder(VIT_B16):
    """Use a small ViT configuration and return its (N, 32) features directly."""

    def __init__(self):
        super().__init__(img_size=16, patch_size=4, d_model=32, n_heads=4, n_layers=1, use_output_head=False)


class BERTForCLIP(BERT):
    """Encode fixed-length captions with a small BERT and a shared first token."""

    def forward(self, input_ids, attn_mask=None):
        """Return (N, D) features at position zero. These captions need no padding."""
        return super().forward(input_ids, return_hidden=True)[:, 0]


def main():
    """Train on one fixed synthetic batch per epoch and report the loss."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    if args.device == "gpu":
        use_gpu()
    else:
        use_cpu()
    set_seed(42)
    xp = backend.xp
    # Eight distinct captions so the diagonal is the only correct match.
    samples = make_shapes_caption(8, image_size=16, n_objects_range=(1, 1), random_state=21)
    images = Tensor(xp.stack([sample["image"] for sample in samples]))
    captions = [sample["text"].split() for sample in samples]
    words = sorted({word for caption in captions for word in caption})
    vocab = {word: i for i, word in enumerate(words, start=1)}
    # Reserve ID 0 for [CLS]. Every caption describes one colored shape.
    tokens = Tensor([[0] + [vocab[word] for word in caption] for caption in captions], dtype=xp.int64)

    text = BERTForCLIP(vocab_size=len(vocab) + 1, max_len=tokens.shape[1], d_model=32, n_heads=4,
                       n_layers=1, keep_prob=1, use_mlm_head=False, use_nsp_head=False)
    model = CLIP(CLIPImageEncoder(VIT_B16_Encoder(), 16), CLIPTextEncoder(text, 16))
    criterion, optimizer = CLIPLoss(), Adam(1e-3)
    for epoch in range(args.epochs):
        model.zero_grad()
        _, _, image_scores, text_scores = model(images, tokens)
        loss = criterion(image_scores, text_scores)
        loss.backward()
        optimizer.step(model.parameters(with_layer=True))
        print(f"Epoch {epoch + 1}/{args.epochs} | loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
