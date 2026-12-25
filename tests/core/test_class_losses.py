"""ignore_index and label_smoothing in ops.nll_loss, ops.cross_entropy and CrossEntropy.

The oracle is torch.nn.functional. With m the set of positions whose label is not ignore_index,

    L = 1/|m| * sum_{i in m} [-(1 - alpha) log p_i[y_i] - alpha/C * sum_c log p_i[c]].
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import _as_numpy, assert_close_torch, check_grad, to_torch

_CLASSES = 5
_SMOOTHING = [0.0, 0.1, 1.0]


def _batch(name, ignore_index):
    """Return logits, labels with a different number of ignored ones per sample, and the class axis."""
    shape, axis = {
        "matrix": ((6, _CLASSES), 1),
        "image": ((3, _CLASSES, 2, 4), 1),
        "sequence-last-axis": ((3, 6, _CLASSES), -1),
    }[name]
    rng = np.random.default_rng(7)
    logits = 2 * rng.normal(size=shape)
    labels = rng.integers(0, _CLASSES, size=np.moveaxis(logits, axis, 1)[:, 0].shape)
    if ignore_index is not None:
        # Sample i keeps its labels except for the last i ones. One more in the middle is ignored.
        for i, row in enumerate(labels.reshape(len(labels), -1)):
            row[len(row) - i :] = ignore_index
        labels.flat[1] = ignore_index
    return logits, labels, axis


def _tensors(ops_backend, logits, labels, dtype=np.float64):
    from lunarlearn.core import Tensor

    x = Tensor(ops_backend.xp.asarray(logits, dtype=dtype), dtype=dtype, requires_grad=True)
    return x, Tensor(ops_backend.xp.asarray(labels), dtype=labels.dtype)


def _compare(ops_backend, name, ignore_index, smoothing, dtype, loss):
    logits, labels, axis = _batch(name, ignore_index)
    x, target = _tensors(ops_backend, logits, labels, dtype)
    actual = loss(x, target, axis)
    actual.backward()

    ref = to_torch(logits, dtype=torch.from_numpy(np.empty(0, dtype)).dtype, requires_grad=True)
    kwargs = {} if ignore_index is None else {"ignore_index": ignore_index}
    expected = F.cross_entropy(
        ref.movedim(axis, 1), to_torch(labels), label_smoothing=smoothing, **kwargs
    )
    expected.backward()
    assert actual.shape == ()
    assert actual.dtype == dtype
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)
    np.testing.assert_array_equal(_as_numpy(target), labels)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("smoothing", _SMOOTHING)
@pytest.mark.parametrize("ignore_index", [None, -100, 0, 2])
@pytest.mark.parametrize("name", ["matrix", "image", "sequence-last-axis"])
def test_cross_entropy_matches_torch(ops_backend, name, ignore_index, smoothing, dtype):
    from lunarlearn.core import ops

    _compare(
        ops_backend, name, ignore_index, smoothing, dtype,
        lambda x, y, axis: ops.cross_entropy(
            x, y, axis=axis, epsilon=0, ignore_index=ignore_index, label_smoothing=smoothing
        ),
    )


@pytest.mark.parametrize("ignore_index", [None, -100, 2])
@pytest.mark.parametrize("name", ["matrix", "sequence-last-axis"])
def test_cross_entropy_layer_passes_the_options(ops_backend, name, ignore_index):
    from lunarlearn.nn.loss import CrossEntropy

    _compare(
        ops_backend, name, ignore_index, 0.2, np.float64,
        lambda x, y, axis: CrossEntropy(
            axis=axis, eps=0, ignore_index=ignore_index, label_smoothing=0.2
        )(x, y),
    )


@pytest.mark.parametrize("ignore_index", [-100, 0, _CLASSES, 255])
@pytest.mark.parametrize("name", ["matrix", "image"])
def test_nll_loss_matches_torch(ops_backend, name, ignore_index):
    from lunarlearn.core import ops

    logits, labels, _ = _batch(name, ignore_index)
    log_probs = F.log_softmax(to_torch(logits), dim=1).numpy()
    x, target = _tensors(ops_backend, log_probs, labels)
    actual = ops.nll_loss(x, target, ignore_index=ignore_index)
    actual.backward()
    ref = to_torch(log_probs, requires_grad=True)
    expected = F.nll_loss(ref, to_torch(labels), ignore_index=ignore_index)
    expected.backward()
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    assert_close_torch(x.grad, ref.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", ["uint8", "int8", "int32"])
def test_small_label_dtypes(ops_backend, dtype):
    # Segmentation masks often mark the border with 255 in uint8.
    from lunarlearn.core import ops

    logits, labels, _ = _batch("image", -1)
    x, target = _tensors(ops_backend, logits, labels.astype(dtype))  # -1 becomes 255 in uint8
    actual = ops.cross_entropy(
        x, target, axis=1, epsilon=0, ignore_index=int(np.asarray(-1).astype(dtype))
    )
    assert_close_torch(actual, F.cross_entropy(to_torch(logits), to_torch(labels), ignore_index=-1))


@pytest.mark.parametrize("smoothing", [0.0, 0.3])
@pytest.mark.parametrize("ignore_index", [None, -100])
def test_gradient_matches_finite_differences(ops_backend, ignore_index, smoothing):
    from lunarlearn.core import ops

    logits, labels, axis = _batch("sequence-last-axis", ignore_index)
    target = ops_backend.xp.asarray(labels)
    # The default epsilon and a large one, which has no counterpart in torch.
    for epsilon in (1e-15, 0.125):
        check_grad(
            lambda x, epsilon=epsilon: ops.cross_entropy(
                x, target, axis=axis, epsilon=epsilon,
                ignore_index=ignore_index, label_smoothing=smoothing,
            ),
            [logits],
        )


@pytest.mark.parametrize("smoothing", _SMOOTHING)
def test_ignored_positions_do_not_matter(ops_backend, smoothing):
    from lunarlearn.core import ops

    logits, labels, axis = _batch("sequence-last-axis", -100)
    results = []
    for value in (None, 50.0, -1e6):
        changed = logits.copy()
        if value is not None:
            changed[labels == -100, 0] = value
        x, target = _tensors(ops_backend, changed, labels)
        out = ops.cross_entropy(
            x, target, axis=axis, ignore_index=-100, label_smoothing=smoothing
        )
        out.backward()
        grad = _as_numpy(x.grad)
        assert np.all(grad[labels == -100] == 0)
        assert np.all(np.any(grad[labels != -100] != 0, axis=-1))
        results.append((out.item(), grad))
    for value, grad in results[1:]:
        assert value == results[0][0]
        np.testing.assert_array_equal(grad, results[0][1])


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_everything_ignored_gives_nan_and_no_gradient(ops_backend, smoothing):
    from lunarlearn.core import ops

    logits = np.random.default_rng(0).normal(size=(3, _CLASSES))
    labels = np.full(3, -100)
    x, target = _tensors(ops_backend, logits, labels)
    out = ops.cross_entropy(x, target, ignore_index=-100, label_smoothing=smoothing)
    out.backward()
    ref = to_torch(logits, requires_grad=True)
    expected = F.cross_entropy(ref, to_torch(labels), label_smoothing=smoothing)
    expected.backward()
    assert np.isnan(expected.item()) and np.isnan(out.item())
    np.testing.assert_array_equal(ref.grad, 0)
    np.testing.assert_array_equal(_as_numpy(x.grad), 0)


@pytest.mark.parametrize("name", ["nll_loss", "cross_entropy"])
@pytest.mark.parametrize("label", [-1, _CLASSES])
def test_other_labels_must_stay_in_range(ops_backend, name, label):
    from lunarlearn.core import ops

    logits, labels, _ = _batch("matrix", -100)
    labels[0] = label
    x, target = _tensors(ops_backend, logits, labels)
    with pytest.raises(ValueError, match=rf"\[0, {_CLASSES}\).*{label}$"):
        getattr(ops, name)(x, target, ignore_index=-100)
    # Without the option -100 is an error, unlike in torch (D-176).
    labels[0] = 0
    x, target = _tensors(ops_backend, logits, labels)
    with pytest.raises(ValueError, match=r"-100$"):
        getattr(ops, name)(x, target)


@pytest.mark.parametrize("dtype", ["float64", "bool"])
def test_ignore_index_keeps_the_check_of_the_label_dtype(ops_backend, dtype):
    from lunarlearn.core import ops

    x, target = _tensors(ops_backend, np.zeros((2, 3)), np.array([1, 0]).astype(dtype))
    with pytest.raises((IndexError, TypeError), match="integer"):
        ops.nll_loss(x, target, ignore_index=0)


@pytest.mark.parametrize("smoothing", [-0.1, 1.1, float("nan")])
def test_label_smoothing_out_of_range(ops_backend, smoothing):
    from lunarlearn.core import ops
    from lunarlearn.nn.loss import CrossEntropy

    x, target = _tensors(ops_backend, np.zeros((2, 3)), np.array([1, 0]))
    with pytest.raises(ValueError, match="label_smoothing"):
        ops.cross_entropy(x, target, label_smoothing=smoothing)
    with pytest.raises(ValueError, match="label_smoothing"):
        CrossEntropy(label_smoothing=smoothing)


@pytest.mark.parametrize("ignore_index", [1.5, True, "0"])
def test_ignore_index_must_be_an_integer(ops_backend, ignore_index):
    from lunarlearn.core import ops

    x, target = _tensors(ops_backend, np.zeros((2, 3)), np.array([1, 0]))
    with pytest.raises(TypeError, match="ignore_index"):
        ops.cross_entropy(x, target, ignore_index=ignore_index)


def test_labels_changed_before_backward(ops_backend):
    # The caller may fill the arrays with the next batch between forward and backward.
    from lunarlearn.core import ops

    logits, labels, axis = _batch("sequence-last-axis", -100)
    grads = []
    for reuse in (False, True):
        x, target = _tensors(ops_backend, logits, labels)
        out = ops.cross_entropy(x, target, axis=axis, ignore_index=-100, label_smoothing=0.1)
        if reuse:
            target.data[...] = 1
        out.backward()
        grads.append(_as_numpy(x.grad))
    np.testing.assert_array_equal(*grads)


def test_hooks_run_once(ops_backend):
    from lunarlearn.core import ops

    logits, labels, axis = _batch("sequence-last-axis", -100)
    x, target = _tensors(ops_backend, logits, labels)
    plain = ops.cross_entropy(x, target, axis=axis, ignore_index=-100, label_smoothing=0.1).item()
    seen = []
    x.register_activation_hook(lambda out: seen.append("logits") or out * 2)
    target.register_activation_hook(lambda out: seen.append("target") or out * 3)
    out = ops.cross_entropy(x, target, axis=axis, ignore_index=-100, label_smoothing=0.1)
    assert seen == ["logits", "target"]
    assert out.item() == pytest.approx(6 * plain, rel=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_autocast_computes_the_loss_in_float32(lunar, gpu, smoothing):
    from lunarlearn.amp import amp
    from lunarlearn.core import Tensor, ops

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    logits, labels, axis = _batch("sequence-last-axis", -100)
    x = Tensor(gpu.asarray(logits), dtype="float16", requires_grad=True)
    with amp.autocast():
        out = ops.cross_entropy(
            x, gpu.asarray(labels), axis=axis, epsilon=0, ignore_index=-100, label_smoothing=smoothing
        )
    out.backward()
    ref = to_torch(logits.astype(np.float16), dtype=torch.float32, requires_grad=True)
    expected = F.cross_entropy(ref.movedim(axis, 1), to_torch(labels), label_smoothing=smoothing)
    expected.backward()
    assert out.dtype == np.float32
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref.grad, rtol=np.finfo(np.float16).eps, atol=1e-6)


@pytest.mark.parametrize("name", ["nll_loss", "cross_entropy"])
def test_wrong_label_after_an_ignored_one(ops_backend, name):
    # One label is read from the device for the check. An ignored label earlier in the batch must
    # not be read instead of the wrong one, which would then select no class or another one.
    from lunarlearn.core import ops

    for wrong in (-1, _CLASSES):
        x, target = _tensors(ops_backend, np.zeros((4, _CLASSES)), np.array([-100, 1, wrong, -100]))
        with pytest.raises(ValueError, match=rf"got {wrong}$"):
            getattr(ops, name)(x, target, ignore_index=-100)


def test_float16_with_more_positions_than_its_largest_number(ops_backend):
    # 66000 positions count, half with the loss 0.5 and half with 2, so the mean is 1.25. Neither
    # the count nor the sum fits in float16, whose largest number is 65504.
    from lunarlearn.core import ops

    labels = np.repeat([0, 1, -100], [33000, 33000, 4000])
    x, target = _tensors(ops_backend, np.tile([-0.5, -2.0], (70000, 1)), labels, np.float16)
    out = ops.nll_loss(x, target, ignore_index=-100)
    out.backward()
    assert out.dtype == np.float16
    assert out.item() == 1.25
    expected = (labels[:, None] == [0, 1]) / -66000
    # Numbers this small are multiples of 2^-24 in float16.
    np.testing.assert_allclose(_as_numpy(x.grad), expected, rtol=0, atol=2.0**-24)


def test_everything_ignored_gives_no_warning(ops_backend):
    # The NaN is documented, so 0 / 0 must not warn, e.g. for a batch with only padding.
    from lunarlearn.core import ops

    x, target = _tensors(ops_backend, np.zeros((3, _CLASSES)), np.full(3, -100))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = ops.cross_entropy(x, target, ignore_index=-100, label_smoothing=0.1)
        out.backward()
    assert np.isnan(out.item())
