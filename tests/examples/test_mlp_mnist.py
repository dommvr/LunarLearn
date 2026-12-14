"""End-to-end check of the MNIST example on CPU."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.network
def test_mlp_mnist_cpu_one_epoch():
    """One epoch should classify at least 90% of the held-out digits correctly."""
    script = Path(__file__).resolve().parents[2] / "examples" / "01_mlp_mnist.py"
    result = subprocess.run(
        [sys.executable, str(script), "--device", "cpu", "--epochs", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = result.stdout.strip().splitlines()[-1]
    assert last_line.startswith("Test accuracy: ")
    assert float(last_line.removeprefix("Test accuracy: ")) >= 0.90
