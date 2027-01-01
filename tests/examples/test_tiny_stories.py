"""Fast offline run of the TinyStories example on stories written by the test."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "04_tiny_stories.py"


def _stories(n, seed):
    # Short, regular stories: a few steps are enough to learn their words.
    rng = np.random.default_rng(seed)
    names = ["Tom", "Sue", "Ben", "Lily", "Max", "Anna"]
    things = ["ball", "cat", "kite", "dog", "cake", "car"]
    colors = ["red", "big", "small", "blue", "happy", "green"]
    out = []
    for _ in range(n):
        name, thing, color = rng.choice(names), rng.choice(things), rng.choice(colors)
        out.append(
            f"Once upon a time, {name} had a {color} {thing}. {name} loved the {thing}.\n"
            f"One day, {name} played with the {thing} in the park. {name} was very happy."
        )
    return "\n<|endoftext|>\n".join(out) + "\n"


@pytest.mark.slow
def test_tiny_stories_example_offline(tmp_path):
    """Learn the stories, save the run and continue every prompt."""
    data = tmp_path / "data" / "tiny_stories"
    data.mkdir(parents=True)
    (data / "TinyStoriesV2-GPT4-train.txt").write_text(_stories(300, 0), encoding="utf-8")
    (data / "TinyStoriesV2-GPT4-valid.txt").write_text(_stories(20, 1), encoding="utf-8")
    out = tmp_path / "run"
    command = [
        sys.executable, str(SCRIPT), "--device", "cpu", "--steps", "60", "--batch-size", "8",
        "--vocab-size", "300", "--d-model", "64", "--n-layers", "2", "--max-stories", "200", "--data-home", str(tmp_path / "data"),
        "--no-download", "--out-dir", str(out), "--prompt", "Once upon a time, Tom",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    print(result.stdout)
    lines = result.stdout.splitlines()

    def value(prefix):
        return next(line.split()[-1] for line in lines if line.startswith(prefix))

    vocab = int(value("Vocabulary size:"))
    loss = float(value("Validation loss:"))
    assert vocab == 300
    # Uniform predictions give ln(300) = 5.70 nats per token.
    assert 0 < loss < math.log(vocab) - 2
    assert int(value("Training stories:")) == 200
    sample = result.stdout.split("Prompt 1:", 1)[1].strip()
    # Sampling may draw <eos> early after so few steps, so ask only for new text.
    assert sample.startswith("Once upon a time, Tom") and len(sample) > len("Once upon a time, Tom")
    for name in ("tokenizer.json", "model.npz"):
        assert (out / name).stat().st_size > 0
    assert list(out.glob("tokens-*.npy"))
    # A second run reuses the saved tokens instead of encoding again.
    again = subprocess.run(command[:5] + ["1"] + command[6:], capture_output=True, text=True, check=True)
    assert "Loaded cached tokens" in again.stdout
