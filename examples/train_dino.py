"""Train a small DINO student on synthetic shapes without labels.

    python examples/train_dino.py --epochs 5
    python examples/train_dino.py --device gpu
"""

import argparse

from lunarlearn.core import Tensor, set_seed, use_cpu, use_gpu
from lunarlearn.data.synthetic import make_shapes
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.models.vision.dino import DINO, dino_loss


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
    images, _ = make_shapes(8, image_size=16, channels=3, random_state=42)
    # The teacher sees two global views. Only the student sees the center crop.
    views = [Tensor(images), Tensor(images[:, :, :, ::-1]), Tensor(images[:, :, 4:12, 4:12])]
    model = DINO(d_model=32, n_heads=4, n_layers=1, img_size=16, patch_size=4,
                 hidden_dim=64, bottleneck_dim=16, out_dim=32, use_multi_crop=True)
    optimizer = Adam(5e-4)
    for epoch in range(args.epochs):
        model.zero_grad()
        # The forward pass applies both temperatures and updates the center.
        students, teachers = model(views)
        loss = dino_loss(students, teachers)
        loss.backward()
        optimizer.step(model.parameters(with_layer=True))
        model.update_teacher()
        print(f"Epoch {epoch + 1}/{args.epochs} | loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
