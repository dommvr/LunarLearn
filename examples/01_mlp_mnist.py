"""Train a small multilayer perceptron to recognize handwritten MNIST digits.

Run from the repository root with LunarLearn installed:
    python examples/01_mlp_mnist.py
    python examples/01_mlp_mnist.py --device gpu
    python examples/01_mlp_mnist.py --device gpu --amp

The first run downloads MNIST. Expect at least 97% test accuracy after
five epochs with the default batch size of 128.
"""

import argparse
from statistics import mean

from lunarlearn.core import set_mixed_precision, set_seed, use_cpu, use_gpu
from lunarlearn.data.dataloader import DataLoader
from lunarlearn.data.datasets import load_mnist
from lunarlearn.nn import Sequential
from lunarlearn.nn.layers import Dense, Flatten
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train import Trainer


def main():
    """Train on the MNIST training split and report held-out test metrics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--epochs", type=int, choices=range(1, 11), default=5)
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
    set_seed(42)
    set_mixed_precision(args.amp)

    train_data = load_mnist(subset="train", as_dataset=True)
    test_data = load_mnist(subset="test", as_dataset=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    # Flatten each 28 x 28 image into 784 features. CrossEntropy takes raw logits.
    model = Sequential(Flatten(), Dense(256, activation="relu"), Dense(10))
    trainer = Trainer(model, Adam(1e-3), CrossEntropy())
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
