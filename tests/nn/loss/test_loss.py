"""Check the public loss classes against PyTorch and the clipping formula."""

import numpy as np
import pytest
import torch.nn.functional as F

from lunarlearn.core.backend.backend import no_grad
from lunarlearn.nn.loss import (
    BinaryCrossEntropy,
    BinaryCrossEntropyWithLogits,
    CrossEntropy,
    MeanSquaredError,
)
from tests.helpers import assert_close_torch, to_torch


def _assert_loss_and_backward(actual, expected, *inputs):
    assert actual.shape == ()
    assert actual.requires_grad
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    expected.backward()
    for ours, reference in inputs:
        assert ours.grad is not None
        assert_close_torch(ours.grad, reference.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tensor_labels", [False, True], ids=["array", "tensor"])
def test_cross_entropy_defaults_match_last_axis_reference(lunar, tensor_labels):
    values = np.array([[[[0.0, -0.5, 2.0], [1.0, -1.0, 0.5]]]])
    labels = np.array([[[2, 0]]], dtype=np.int64)
    logits = lunar.Tensor(values, requires_grad=True)
    targets = lunar.Tensor(labels, dtype=labels.dtype) if tensor_labels else labels
    ref_logits = to_torch(values, requires_grad=True)

    actual = CrossEntropy()(logits, targets)

    # Each shifted exponential gets eps, so Z becomes Z + C * eps.
    # The difference in the loss is log1p(C * eps / Z) at each position.
    shifted = ref_logits - ref_logits.amax(dim=-1, keepdim=True)
    normalizer = shifted.exp().sum(dim=-1)
    correction = (values.shape[-1] * 1e-8 / normalizer).log1p().mean()
    expected = F.cross_entropy(ref_logits.movedim(-1, 1), to_torch(labels)) + correction
    _assert_loss_and_backward(actual, expected, (logits, ref_logits))


def test_cross_entropy_channel_axis_and_extreme_logits_match_torch(lunar):
    values = np.array([
        [[[1000.0, -1000.0]], [[999.0, 1000.0]], [[-1000.0, 999.0]]],
        [[[999.0, -1000.0]], [[-1000.0, 999.0]], [[1000.0, 1000.0]]],
    ])
    labels = np.array([[[0, 0]], [[2, 1]]], dtype=np.int64)
    logits = lunar.Tensor(values, requires_grad=True)
    ref_logits = to_torch(values, requires_grad=True)

    actual = CrossEntropy(axis=1, eps=0)(logits, labels)
    expected = F.cross_entropy(ref_logits, to_torch(labels))

    _assert_loss_and_backward(actual, expected, (logits, ref_logits))


@pytest.mark.parametrize("label", [-1, 3], ids=["negative", "class-count"])
def test_cross_entropy_rejects_out_of_range_indices(lunar, label):
    logits = lunar.Tensor([[0.5, -0.5, 2.0], [-1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match=rf"\[0, 3\).*{label}$"):
        CrossEntropy()(logits, np.array([1, label], dtype=np.int64))


def test_cross_entropy_requires_target_shape_without_class_axis(lunar):
    logits = lunar.Tensor([[0.5, -0.5, 2.0], [-1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match=r"target must have shape \(2,\)"):
        CrossEntropy()(logits, np.array([[1], [0]], dtype=np.int64))


@pytest.mark.parametrize(
    ("values", "labels"),
    [
        pytest.param([[1.0, -2.0], [0.5, 3.0]], [[2.0, 1.0], [0.0, -1.0]], id="matrix"),
        pytest.param([[1.0], [-2.0]], [2.0, 0.5, -1.0], id="broadcast"),
        pytest.param([1.5], [-2.0], id="singleton"),
    ],
)
def test_mean_squared_error_matches_torch_on_both_arguments(lunar, values, labels):
    predictions = lunar.Tensor(values, requires_grad=True)
    targets = lunar.Tensor(labels, requires_grad=True)
    ref_predictions = to_torch(predictions, requires_grad=True)
    ref_targets = to_torch(targets, requires_grad=True)

    actual = MeanSquaredError()(predictions, targets)
    if ref_predictions.shape == ref_targets.shape:
        expected = F.mse_loss(ref_predictions, ref_targets)
    else:
        with pytest.warns(UserWarning, match="broadcasting"):
            expected = F.mse_loss(ref_predictions, ref_targets)

    _assert_loss_and_backward(
        actual, expected, (predictions, ref_predictions), (targets, ref_targets)
    )


_BCE = (BinaryCrossEntropy, F.binary_cross_entropy, [0.15, 0.7, 0.4])
_BCE_LOGITS = (BinaryCrossEntropyWithLogits, F.binary_cross_entropy_with_logits, [-2.0, 1.5, -0.4])


@pytest.mark.parametrize(
    ("loss_cls", "reference", "values"),
    [pytest.param(*_BCE, id="bce"), pytest.param(*_BCE_LOGITS, id="logits")],
)
@pytest.mark.parametrize(
    "label_dtype", [np.float64, np.int64, np.bool_], ids=["float", "int", "bool"]
)
def test_binary_loss_values_and_gradients_match_torch(
    lunar, loss_cls, reference, values, label_dtype
):
    predictions = lunar.Tensor(values, requires_grad=True)
    labels = np.array([0, 1, 1], dtype=label_dtype)
    targets = lunar.Tensor(labels, dtype=label_dtype)
    ref_predictions = to_torch(predictions, requires_grad=True)

    actual = loss_cls()(predictions, targets)
    expected = reference(ref_predictions, to_torch(labels.astype(np.float64)))

    _assert_loss_and_backward(actual, expected, (predictions, ref_predictions))


@pytest.mark.parametrize(
    ("kwargs", "eps"),
    [pytest.param({}, 1e-8, id="default"), pytest.param({"eps": 0.05}, 0.05, id="custom")],
)
def test_binary_cross_entropy_clips_endpoint_probabilities(lunar, kwargs, eps):
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0.0, 1.0, 0.0, 1.0])
    predictions = lunar.Tensor(probabilities, requires_grad=True)

    actual = BinaryCrossEntropy(**kwargs)(predictions, lunar.Tensor(labels))

    log_p = np.log(np.clip(probabilities, eps, 1 - eps))
    log_q = np.log(np.clip(1 - probabilities, eps, 1 - eps))
    expected = -(labels * log_p + (1 - labels) * log_q).mean()
    assert actual.shape == ()
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    # Both clipped log arguments are constant near p = 0 and p = 1.
    assert_close_torch(predictions.grad, np.zeros_like(probabilities))


@pytest.mark.parametrize(
    ("loss_cls", "reference", "values", "target_shape"),
    [
        pytest.param(*_BCE, (3, 1), id="bce-column"),
        pytest.param(*_BCE, (3,), id="bce-vector"),
        pytest.param(*_BCE_LOGITS, (3, 1), id="logits-column"),
        pytest.param(
            *_BCE_LOGITS, (3,), id="logits-vector",
            marks=pytest.mark.xfail(strict=True, reason="K-287"),
        ),
    ],
)
def test_binary_loss_pairs_one_target_with_each_prediction(
    lunar, loss_cls, reference, values, target_shape
):
    labels = np.array([[0.0], [1.0], [1.0]])
    predictions = lunar.Tensor(np.array(values).reshape(3, 1), requires_grad=True)
    ref_predictions = to_torch(predictions, requires_grad=True)

    actual = loss_cls()(predictions, lunar.Tensor(labels.reshape(target_shape)))
    expected = reference(ref_predictions, to_torch(labels))

    _assert_loss_and_backward(actual, expected, (predictions, ref_predictions))


@pytest.mark.parametrize(
    ("loss_cls", "values", "targets"),
    [
        pytest.param(CrossEntropy, [[0.5, 1.0]], np.array([1]), id="cross-entropy"),
        pytest.param(MeanSquaredError, [0.5, -1.0], [0.0, 1.0], id="mse"),
        pytest.param(BinaryCrossEntropy, [0.2, 0.75], [0.0, 1.0], id="bce"),
        pytest.param(BinaryCrossEntropyWithLogits, [-1.0, 1.0], [0.0, 1.0], id="logits"),
    ],
)
def test_loss_no_grad_leaves_no_graph(lunar, loss_cls, values, targets):
    predictions = lunar.Tensor(values, requires_grad=True)
    labels = lunar.Tensor(targets, dtype=np.asarray(targets).dtype)

    with no_grad():
        actual = loss_cls()(predictions, labels)

    assert actual.shape == ()
    assert not actual.requires_grad
    assert not actual._prev
    actual.backward()
    assert predictions.grad is None
