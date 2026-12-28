"""Train YOLOv3 on a tiny batch of synthetic shapes at three detection scales.

    python examples/train_yolo.py --epochs 1
    python examples/train_yolo.py --device gpu
"""

import argparse

from lunarlearn.core import Tensor, set_dtype, set_seed, use_cpu, use_gpu
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic import make_shapes_detection
from lunarlearn.nn.loss import YOLOLoss
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.models.detection import YOLOv3
from lunarlearn.train.models.detection.utils import build_targets_per_scale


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
    set_dtype("float32")
    xp = backend.xp
    samples = make_shapes_detection(2, image_size=32, channels=3, max_objects=2, random_state=42)
    images = Tensor(xp.stack([sample["image"] for sample in samples]))
    boxes = []
    for sample in samples:
        # Convert pixel corners to (class, center_x, center_y, width, height).
        lo, hi = sample["boxes"][:, :2], sample["boxes"][:, 2:]
        boxes.append(xp.column_stack((sample["labels"], (lo + hi) / 2, hi - lo)))

    anchors = [xp.array([[side, side]], dtype=xp.float32) for side in (4, 8, 12)]
    settings = anchors, [8, 16, 32], 3, (32, 32)
    targets = build_targets_per_scale(boxes, *settings)
    model = YOLOv3(num_classes=3, num_anchors_per_scale=1)
    criterion, optimizer = YOLOLoss(*settings), SGD(1e-4)
    for epoch in range(args.epochs):
        model.zero_grad()
        loss, *_ = criterion(model(images), targets)
        loss.backward()
        optimizer.step(model.parameters(with_layer=True))
        print(f"Epoch {epoch + 1}/{args.epochs} | loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
