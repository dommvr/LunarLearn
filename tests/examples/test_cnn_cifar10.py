"""End-to-end check of the CIFAR-10 example on GPU."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.gpu
def test_cnn_cifar10_gpu_one_epoch():
    """One epoch should classify at least 35% of the test images correctly."""
    script = Path(__file__).resolve().parents[2] / "examples" / "02_cnn_cifar10.py"
    result = subprocess.run(
        [sys.executable, str(script), "--device", "gpu", "--epochs", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = result.stdout.strip().splitlines()[-1]
    print(last_line)
    assert last_line.startswith("Test accuracy: ")
    assert float(last_line.removeprefix("Test accuracy: ")) >= 0.35
