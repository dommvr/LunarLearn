"""Classification accuracy against flattened sklearn labels."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from lunarlearn.train.utils import accuracy


LABELS = pytest.mark.xfail(strict=True, reason="K-281")


@pytest.mark.parametrize(
    "kind,tensor",
    [
        ("indices", False),
        ("indices", True),
        ("one_hot", False),
        pytest.param("one_hot", True, marks=LABELS),
        ("binary", False),
        ("binary", True),
        ("column", False),
        ("column", True),
        pytest.param("maps", False, marks=LABELS),
        pytest.param("maps", True, marks=LABELS),
        pytest.param("perfect_maps", False, marks=LABELS),
        pytest.param("perfect_maps", True, marks=LABELS),
    ],
)
def test_accuracy(lunar, tensor, kind):
    labels = np.array([0, 1, 2, 1])
    predicted = np.array([0, 2, 2, 1])
    scores = np.eye(3)[predicted]
    targets = labels
    options = {}
    if kind == "one_hot":
        targets = np.eye(3)[labels]
    elif kind in ("binary", "column"):
        scores = np.array([[0.1], [0.6], [0.8], [0.9]])
        labels = np.array([0, 1, 1, 0])
        predicted = np.array([0, 1, 1, 1])
        if kind == "column":
            options["threshold"] = 0.7
            predicted = np.array([0, 0, 1, 1])
        targets = labels[:, None] if kind == "column" else labels
    elif kind in ("maps", "perfect_maps"):
        labels = np.arange(32).reshape(2, 4, 4) % 3
        predicted = labels.copy()
        if kind == "maps":
            predicted[0, 0, :] = (predicted[0, 0, :] + 1) % 3
        scores = np.eye(3)[predicted].transpose(0, 3, 1, 2)
        targets = labels

    expected = accuracy_score(labels.ravel(), predicted.ravel())
    actual = accuracy(
        lunar.Tensor(scores), lunar.Tensor(targets) if tensor else targets, **options
    )
    assert 0 <= actual <= 1
    assert actual == pytest.approx(expected)
