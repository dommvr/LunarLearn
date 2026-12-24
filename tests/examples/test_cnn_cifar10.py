"""Checks of the CIFAR-10 example: one real epoch on GPU, and checkpoints on synthetic images."""

import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.data import datasets
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.train import Trainer
from lunarlearn.train.callbacks import ModelCheckpoint

_SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "02_cnn_cifar10.py"


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.gpu
def test_cnn_cifar10_gpu_one_epoch():
    """One epoch should classify at least 35% of the test images correctly."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--device", "gpu", "--epochs", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = result.stdout.strip().splitlines()[-1]
    print(last_line)
    assert last_line.startswith("Test accuracy: ")
    assert float(last_line.removeprefix("Test accuracy: ")) >= 0.35


@pytest.mark.xfail(strict=True, reason="Z-183")
def test_checkpoint_and_learning_rate(lunar, monkeypatch, tmp_path):
    def images(subset, as_dataset):
        rng = np.random.default_rng(len(subset))
        return ArrayDataset(rng.random((4, 3, 32, 32), dtype=np.float32), np.arange(4))

    trainers = []
    path = tmp_path / "cnn.npz"
    train = Trainer.train

    def with_checkpoint(self, *args, **kwargs):
        trainers.append(self)
        self.register_callbacks(ModelCheckpoint(path, save_best_only=False))
        train(self, *args, **kwargs)

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    monkeypatch.setattr(datasets, "load_cifar10", images)
    monkeypatch.setattr(Trainer, "train", with_checkpoint)
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), "--epochs", "3", "--batch-size", "2"])
    runpy.run_path(str(_SCRIPT), run_name="__main__")

    # Cosine annealing from 2e-3 to zero over three epochs, stepped at the start of each epoch.
    expected = 2e-3 * (1 + np.cos(np.pi * np.arange(3) / 3)) / 2
    (trainer,) = trainers
    np.testing.assert_allclose([record["lr"] for record in trainer.history.records], expected, rtol=1e-6)
    state = lunarlearn.load(path)
    assert state["trained_epochs"] == 3
    assert state["optimizer"]["scheduler"]["_type"] == "CosineAnnealing"
