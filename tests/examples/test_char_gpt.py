"""End-to-end convergence check for the Tiny Shakespeare example."""

import math
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.gpu
def test_char_gpt_gpu_50_steps():
    """Beat uniform predictions by at least half a nat on held-out text."""
    script = Path(__file__).resolve().parents[2] / "examples" / "03_char_gpt.py"
    result = subprocess.run(
        [sys.executable, str(script), "--device", "gpu", "--steps", "50"],
        capture_output=True,
        text=True,
        check=True,
    )
    print(result.stdout)
    lines = result.stdout.splitlines()
    vocab = int(next(line.split()[-1] for line in lines if line.startswith("Vocabulary size:")))
    loss = float(next(line.split()[-1] for line in lines if line.startswith("Validation loss:")))
    assert vocab == 65
    assert 0 <= loss < math.log(vocab) - 0.5
