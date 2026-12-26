"""Class probabilities as the target of ops.cross_entropy and CrossEntropy.

The oracle is torch.nn.functional.cross_entropy. With n positions, i.e. the size of the logits
without the class axis, and y' = (1 - alpha) * y + alpha / C,

    L = -1/n * sum_i sum_c y'_ic * log p_ic.
"""

import numpy as np
import pytest
import torch.nn.functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import _as_numpy, assert_close_torch, check_grad, to_torch

_CLASSES = 5
_SHAPES = {
    "matrix": ((6, _CLASSES), 1),
    "image": ((3, _CLASSES, 2, 4), 1),
    "sequence-last-axis": ((3, 6, _CLASSES), -1),
}


def _batch(name):
    """Return logits, probabilities and the class axis. The rows of the first sample sum to 2."""
    shape, axis = _SHAPES[name]
    rng = np.random.default_rng(11)
    logits = 2 * rng.normal(size=shape)
    y = np.exp(rng.normal(size=shape))
    y /= y.sum(axis=axis, keepdims=True)
    y[0] *= 2  # torch neither checks nor normalizes the rows
    return logits, y, axis


def _tensor(ops_backend, values, dtype=np.float64, requires_grad=False):
    from lunarlearn.core import Tensor

    return Tensor(ops_backend.xp.asarray(values, dtype=dtype), dtype=dtype, requires_grad=requires_grad)


def _torch_loss(logits, y, axis, smoothing=0.0):
    """Return the loss of torch, whose class axis is always 1, and the two leaves."""
    x, target = to_torch(logits, requires_grad=True), to_torch(y, requires_grad=True)
    loss = F.cross_entropy(x.movedim(axis, 1), target.movedim(axis, 1), label_smoothing=smoothing)
    return loss, x, target


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("smoothing", [0.0, 0.1, 1.0])
@pytest.mark.parametrize("name", _SHAPES)
def test_loss_and_both_gradients_match_torch(ops_backend, name, smoothing, dtype):
    from lunarlearn.core import ops

    logits, y, axis = (np.asarray(a, dtype) if i < 2 else a for i, a in enumerate(_batch(name)))
    x, target = (_tensor(ops_backend, a, dtype, requires_grad=True) for a in (logits, y))
    actual = ops.cross_entropy(x, target, axis=axis, epsilon=0, label_smoothing=smoothing)
    actual.backward()
    expected, ref_x, ref_y = _torch_loss(logits, y, axis, smoothing)
    expected.backward()
    assert actual.shape == ()
    assert actual.dtype == x.grad.dtype == target.grad.dtype == dtype
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(target.grad, ref_y.grad)
    np.testing.assert_array_equal(_as_numpy(target), y)


@pytest.mark.parametrize("tracked", ["logits", "target"])
def test_only_one_operand_needs_a_gradient(ops_backend, tracked):
    from lunarlearn.core import ops

    logits, y, axis = _batch("matrix")
    x = _tensor(ops_backend, logits, requires_grad=tracked == "logits")
    target = _tensor(ops_backend, y, requires_grad=tracked == "target")
    ops.cross_entropy(x, target, axis=axis, epsilon=0).backward()
    expected, ref_x, ref_y = _torch_loss(logits, y, axis)
    expected.backward()
    grads = {"logits": (x.grad, ref_x.grad), "target": (target.grad, ref_y.grad)}
    assert_close_torch(*grads.pop(tracked))
    ((other, _),) = grads.values()
    assert other is None


def test_gradient_formula(ops_backend):
    # For rows that sum to 1 the gradient of the logits is (p - y) / n.
    from lunarlearn.core import ops

    logits, y, _ = _batch("matrix")
    y[0] /= 2
    x = _tensor(ops_backend, logits, requires_grad=True)
    ops.cross_entropy(x, _tensor(ops_backend, y), epsilon=0).backward()
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(_as_numpy(x.grad), (p - y) / len(y), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("kind", ["tensor", "device-array", "numpy", "list"])
def test_layer_takes_every_kind_of_target(ops_backend, kind):
    from lunarlearn.nn.loss import CrossEntropy

    logits, y, axis = _batch("sequence-last-axis")
    x = _tensor(ops_backend, logits, requires_grad=True)
    target = {
        "tensor": lambda: _tensor(ops_backend, y),
        "device-array": lambda: ops_backend.xp.asarray(y),
        "numpy": lambda: y,
        "list": y.tolist,
    }[kind]()
    actual = CrossEntropy(axis=axis, eps=0, label_smoothing=0.2)(x, target)
    actual.backward()
    expected, ref_x, _ = _torch_loss(logits, y, axis, 0.2)
    expected.backward()
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref_x.grad)


def test_parameter_as_target(ops_backend):
    # Soft labels can be learned.
    from lunarlearn.core import Parameter, ops

    logits, y, _ = _batch("matrix")
    x, target = _tensor(ops_backend, logits), Parameter(ops_backend.xp.asarray(y))
    actual = ops.cross_entropy(x, target, epsilon=0)
    actual.backward()
    expected, _, ref_y = _torch_loss(logits, y, 1)
    expected.backward()
    assert_close_torch(actual, expected)
    assert_close_torch(target.grad, ref_y.grad)


@pytest.mark.parametrize("axis", [None, (0, 1)])
def test_one_class_axis(ops_backend, axis):
    from lunarlearn.core import ops

    logits, y, _ = _batch("matrix")
    with pytest.raises(TypeError):
        ops.cross_entropy(_tensor(ops_backend, logits), _tensor(ops_backend, y), axis=axis)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
@pytest.mark.parametrize("epsilon", [0, 0.125])
@pytest.mark.parametrize("name", _SHAPES)
def test_one_hot_equals_class_numbers(ops_backend, name, epsilon, smoothing):
    from lunarlearn.core import ops

    logits, y, axis = _batch(name)
    labels = y.argmax(axis=axis)
    one_hot = np.moveaxis(np.eye(_CLASSES)[labels], -1, axis)
    results = []
    for target in (_tensor(ops_backend, labels, np.int64), _tensor(ops_backend, one_hot)):
        x = _tensor(ops_backend, logits, requires_grad=True)
        out = ops.cross_entropy(x, target, axis=axis, epsilon=epsilon, label_smoothing=smoothing)
        out.backward()
        results.append((out.item(), _as_numpy(x.grad)))
    for by_number, by_probability in zip(*results, strict=True):
        np.testing.assert_allclose(by_probability, by_number, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("smoothing", [0.0, 0.3])
@pytest.mark.parametrize("name", _SHAPES)
def test_gradients_match_finite_differences(ops_backend, name, smoothing):
    from lunarlearn.core import ops

    logits, y, axis = _batch(name)
    # The default epsilon and a large one, which has no counterpart in torch.
    for epsilon in (1e-15, 0.125):
        check_grad(
            lambda x, target, epsilon=epsilon: ops.cross_entropy(
                x, target, axis=axis, epsilon=epsilon, label_smoothing=smoothing
            ),
            [logits, y],
        )


@pytest.mark.parametrize("target_dtype", [np.float16, np.float64])
def test_loss_has_the_dtype_of_the_logits(ops_backend, target_dtype):
    from lunarlearn.core import ops

    logits, y, _ = _batch("matrix")
    x = _tensor(ops_backend, logits, np.float32, requires_grad=True)
    target = _tensor(ops_backend, y, target_dtype, requires_grad=True)
    out = ops.cross_entropy(x, target, epsilon=0)
    out.backward()
    assert out.dtype == x.grad.dtype == np.float32
    assert target.grad.dtype == target_dtype
    expected, ref_x, _ = _torch_loss(logits.astype(np.float32), y.astype(target_dtype).astype(np.float32), 1)
    expected.backward()
    assert_close_torch(out, expected)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("dtype", ["int64", "uint8", "bool"])
def test_integer_one_hot_is_rejected(ops_backend, dtype):
    from lunarlearn.core import ops
    from lunarlearn.nn.loss import CrossEntropy

    # A square batch: the message must not depend on N != C.
    one_hot = np.eye(3, dtype=dtype)
    x = _tensor(ops_backend, np.zeros((3, 3)))
    for target in (_tensor(ops_backend, one_hot, dtype), one_hot.tolist()):
        for loss in (ops.cross_entropy, CrossEntropy()):
            with pytest.raises(ValueError, match="floating-point"):
                loss(x, target)


@pytest.mark.parametrize(
    ("shape", "axis", "target_shape"),
    [
        ((4, 3), 1, (4,)),  # class numbers stored as floats
        ((4, 3), 1, (3, 4)),
        ((4, 3), 1, (1, 3)),  # would broadcast
        ((4, 3), 1, (4, 1)),
        ((2, 6, 3), -1, (2, 3, 6)),  # the class axis at another position
    ],
)
def test_probabilities_need_the_shape_of_the_logits(ops_backend, shape, axis, target_shape):
    from lunarlearn.core import ops

    x = _tensor(ops_backend, np.zeros(shape))
    with pytest.raises(ValueError, match="target.*shape"):
        ops.cross_entropy(x, _tensor(ops_backend, np.zeros(target_shape)), axis=axis)


def test_logits_need_two_axes(ops_backend):
    from lunarlearn.core import ops

    values = _tensor(ops_backend, np.full(3, 1 / 3))
    with pytest.raises(ValueError, match="at least two axes"):
        ops.cross_entropy(values, values)


@pytest.mark.parametrize("ignore_index", [-100, 0])
def test_ignore_index_needs_class_numbers(ops_backend, ignore_index):
    from lunarlearn.core import ops
    from lunarlearn.nn.loss import CrossEntropy

    logits, y, _ = _batch("matrix")
    x, target = _tensor(ops_backend, logits), _tensor(ops_backend, y)
    with pytest.raises(ValueError, match="ignore_index"):
        ops.cross_entropy(x, target, ignore_index=ignore_index)
    with pytest.raises(ValueError, match="ignore_index"):
        CrossEntropy(ignore_index=ignore_index)(x, target)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
@pytest.mark.parametrize("as_tensor", [False, True], ids=["array", "tensor"])
def test_target_changed_before_backward(ops_backend, as_tensor, smoothing):
    # The caller may fill the array with the next batch between forward and backward.
    from lunarlearn.core import ops

    logits, y, axis = _batch("sequence-last-axis")
    grads = []
    for reuse in (False, True):
        x = _tensor(ops_backend, logits, requires_grad=True)
        array = ops_backend.xp.asarray(y.copy())
        target = _tensor(ops_backend, array) if as_tensor else array
        out = ops.cross_entropy(x, target, axis=axis, label_smoothing=smoothing)
        if reuse:
            (target.data if as_tensor else target)[...] = 1
        out.backward()
        grads.append(_as_numpy(x.grad))
    np.testing.assert_array_equal(*grads)


def test_hooks_run_once(ops_backend):
    from lunarlearn.core import ops

    logits, y, axis = _batch("sequence-last-axis")
    x, target = _tensor(ops_backend, logits), _tensor(ops_backend, y)
    plain = ops.cross_entropy(x, target, axis=axis, label_smoothing=0.1).item()
    seen = []
    x.register_activation_hook(lambda out: seen.append("logits") or out * 2)
    target.register_activation_hook(lambda out: seen.append("target") or out * 3)
    out = ops.cross_entropy(x, target, axis=axis, label_smoothing=0.1)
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
    logits, y, axis = _batch("sequence-last-axis")
    x, target = (Tensor(gpu.asarray(a), dtype="float16", requires_grad=True) for a in (logits, y))
    with amp.autocast():
        out = ops.cross_entropy(x, target, axis=axis, epsilon=0, label_smoothing=smoothing)
    out.backward()
    expected, ref_x, ref_y = _torch_loss(
        *(a.astype(np.float16).astype(np.float32) for a in (logits, y)), axis, smoothing
    )
    expected.backward()
    assert out.dtype == np.float32
    assert_close_torch(out, expected)
    for actual, ref in ((x, ref_x), (target, ref_y)):
        assert actual.grad.dtype == np.float16
        assert_close_torch(actual.grad, ref.grad, rtol=np.finfo(np.float16).eps, atol=1e-6)
