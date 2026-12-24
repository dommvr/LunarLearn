"""Train a convolutional network on 32 x 32 RGB images from CIFAR-10.

Run from the repository root with LunarLearn installed:
    python examples/02_cnn_cifar10.py --device gpu
    python examples/02_cnn_cifar10.py --device gpu --amp
    python examples/02_cnn_cifar10.py --device cpu --epochs 1

The first run downloads CIFAR-10. The goal is at least 70% accuracy on
the 10,000 test images. Training on CPU can take a long time.
"""

import argparse
from statistics import mean

from lunarlearn.core import set_dtype, set_mixed_precision, set_seed, use_cpu, use_gpu
from lunarlearn.data.dataloader import DataLoader
from lunarlearn.data.datasets import load_cifar10
from lunarlearn.nn import Sequential
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, Dense, GlobalAveragePool2D, MaxPool2D, ReLU
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.optim.schedulers import CosineAnnealing
from lunarlearn.train import Trainer


def main():
    """Train on CIFAR-10 and report loss and accuracy on the full test split."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--epochs", type=int, choices=range(1, 16), default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on the GPU.")
    args = parser.parse_args()
    if args.amp and args.device == "cpu":
        parser.error("--amp requires --device gpu")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.device == "gpu":
        use_gpu()
    else:
        use_cpu()
    set_dtype("float32")
    set_seed(42)
    set_mixed_precision(args.amp)

    train_data = load_cifar10(subset="train", as_dataset=True)
    test_data = load_cifar10(subset="test", as_dataset=True)
    # Reduce N, H and W, keeping one mean and standard deviation per RGB channel.
    channel_mean = train_data.X.mean(axis=(0, 2, 3), dtype="float64", keepdims=True)
    channel_std = train_data.X.std(axis=(0, 2, 3), dtype="float64", keepdims=True)
    for data in (train_data, test_data):
        data.X -= channel_mean
        data.X /= channel_std
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # Pool from 32 to 16, 8 and 4 pixels per side. BatchNorm supplies the bias.
    layers = []
    for i, filters in enumerate((32, 48, 64, 96, 128, 128), start=1):
        layers.extend([Conv2D(filters, 3, padding=1, bias=False), BatchNorm2D(), ReLU()])
        if i in (1, 3, 4):
            layers.append(MaxPool2D(2, 2))
    model = Sequential(*layers, GlobalAveragePool2D(), Dense(10))
    optimizer = Adam(2e-3)
    # The optimizer owns its schedule, so a Trainer checkpoint can save both.
    optimizer.scheduler = CosineAnnealing(optimizer, "learning_rate", args.epochs)
    trainer = Trainer(model, optimizer, CrossEntropy())
    trainer.train(train_loader, epochs=args.epochs, train_amp=args.amp, eval_amp=args.amp)

    records = trainer.history.records
    if len(records) > 1:
        epoch_time = mean(record["time"] for record in records[1:])
        print(f"Mean epoch time after warm-up: {epoch_time:.3f} s")
    if args.amp:
        print("AMP loss scale by epoch:", [record["scale"] for record in records])

    loss, accuracy = trainer.evaluate(test_loader, enable_amp=args.amp)
    print(f"Test loss: {loss:.6f}")
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
