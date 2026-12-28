"""Offline training examples and ViT batch semantics."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.train.models import zoo_checks as zoo


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    pytest.param("train_clip", marks=pytest.mark.xfail(strict=True, reason="K-904")),  # Then K-026.
    pytest.param("train_dino", marks=pytest.mark.xfail(strict=True, reason="K-026")),
    pytest.param("train_yolo", marks=pytest.mark.xfail(strict=True, reason="K-993")),
])
def test_one_epoch(name):
    script = Path(__file__).resolve().parents[2] / "examples" / f"{name}.py"
    result = subprocess.run([sys.executable, str(script), "--device", "cpu", "--epochs", "1"],
                            capture_output=True, text=True, check=True)
    lines = [line for line in result.stdout.splitlines() if line.startswith("Epoch ")]
    assert len(lines) == 1 and lines[0].startswith("Epoch 1/1")
    loss = float(lines[0].split("loss=")[1])
    assert math.isfinite(loss) and loss > 0


@pytest.mark.xfail(strict=True, reason="K-904")
def test_clip_image_batch(lunar):
    # K-931 is hidden by the module-level CLIPLoss constructor.
    from examples.train_clip import VIT_B16_Encoder

    model = VIT_B16_Encoder()
    images = zoo.image(2, 3, 16, 16)
    both = zoo.predict(model, images)
    assert both.ndim == 2 and both.shape[0] == 2
    assert not np.allclose(both.data[0], both.data[1])
    for i in range(2):
        single = zoo.predict(model, images[i:i + 1])
        np.testing.assert_allclose(both.data[i:i + 1], single.data, rtol=1e-8, atol=1e-10)
