"""Classification accuracy against flattened sklearn labels."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from lunarlearn.train.utils import accuracy


@pytest.mark.parametrize(
    "kind,tensor",
    [
        ("indices", False),
        ("indices", True),
        ("one_hot", False),
        pytest.param("one_hot", True),
        ("binary", False),
        ("binary", True),
        ("column", False),
        ("column", True),
        pytest.param("maps", False),
        pytest.param("maps", True),
        pytest.param("perfect_maps", False),
        pytest.param("perfect_maps", True),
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


@pytest.mark.parametrize("spatial", [(), (2, 3)])
def test_accuracy_rejects_column_indices(lunar, spatial):
    scores = lunar.Tensor(np.zeros((4, 3, *spatial)))
    labels = np.zeros((4, 1, *spatial), dtype=int)
    with pytest.raises(ValueError) as error:
        accuracy(scores, labels)
    assert str(labels.shape) in str(error.value)
    assert str((4, *spatial)) in str(error.value)


@pytest.mark.parametrize("ignored", [-100, 1])
def test_masked_accuracy(lunar, ignored):
    scores = lunar.Tensor(np.eye(3)[[[0, 1, 0, 2], [2, 0, 1, 1]]])
    labels = np.array([[0, ignored, ignored, 0], [2, 2, ignored, 0]])
    assert accuracy(scores, labels, axis=-1, ignore_index=ignored) == pytest.approx(2 / 5)
    assert np.isnan(accuracy(scores, np.full_like(labels, ignored), axis=-1, ignore_index=ignored))


def test_soft_class_last(lunar):
    labels = np.eye(3)[[[2, 1], [1, 0]]]
    scores = lunar.Tensor(np.eye(3)[[[2, 0], [1, 0]]])
    assert accuracy(scores, 0.7 * labels + 0.3 * labels[::-1], axis=-1) == 0.75


@pytest.mark.parametrize("axis", [1, -1])
@pytest.mark.parametrize("column", [False, True])
def test_masked_binary_accuracy(lunar, axis, column):
    scores = lunar.Tensor([[0.9], [0.2], [0.7], [0.1], [0.8]])
    labels = np.array([1, 1, 0, 255, 255], dtype=np.uint8)  # One hit in the three labeled rows.
    if column:
        labels = labels[:, None]
    assert accuracy(scores, labels, axis=axis, ignore_index=255) == pytest.approx(1 / 3)
