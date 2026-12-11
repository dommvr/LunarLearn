"""Input cases and reference operations for the public functions in ops.py."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class InputCase:
    """Host-side inputs. Arrays represent tensor operands, including in lists."""

    name: str
    args: tuple
    kwargs: dict = field(default_factory=dict)
    smooth: bool = True


@dataclass(frozen=True)
class OpSpec:
    """Operation metadata shared by CPU and GPU tests.

    torch_op identifies the PyTorch counterpart. Adapt argument conventions in
    the group tests where signatures differ. grad_args gives positional indices
    of differentiable tensor operands. A sequence argument means its tensors
    can receive gradients. An empty tuple means the operation is nondifferentiable.
    """

    name: str
    group: str
    torch_op: Callable | None
    inputs: Callable[[], tuple[InputCase, ...]]
    grad_args: tuple[int, ...] = ()

    @property
    def differentiable(self):
        """Whether the operation supports autograd for any positional argument."""
        return bool(self.grad_args)


def _case(name, *args, smooth=True, **kwargs):
    return InputCase(name, args, kwargs, smooth)


def _example(*args, **kwargs):
    # Copy any array into a Tensor only when the test knows its backend and dtype.
    return lambda: (_case("default", *args, **kwargs),)


def _unary():
    return (
        _case("matrix", np.array([[-1.2, 0.3, 0.8], [1.4, -0.5, 0.2]])),
        _case("scalar", np.array(0.7)),
        _case("empty", np.empty((2, 0))),
    )


def _positive_unary():
    return tuple(
        _case(case.name, np.asarray(np.abs(case.args[0]))) for case in _unary()
    )


def _binary():
    return (
        _case(
            "same-shape",
            np.array([[-1.4, 0.4, 1.2], [1.1, -0.6, 0.8]]),
            np.array([[0.7, 1.2, -0.4], [1.7, -0.8, 1.1]]),
        ),
        _case("broadcast", np.array([[-1.4], [0.8]]), np.array([0.7, 1.2, -0.4])),
        _case("scalar", np.array(0.8), np.array(1.7)),
        _case("empty", np.empty((2, 0)), np.empty((1, 0))),
    )


def _powers():
    # Positive bases make the derivative w.r.t. a real exponent well-defined.
    return (
        *(
            _case(case.name, np.asarray(np.abs(case.args[0])), case.args[1])
            for case in _binary()
        ),
        # A zero base or a zero exponent, where the derivative formulas give 0 * inf.
        _case(
            "zero",
            np.array([0.0, 0.0, 0.0, 1.5]),
            np.array([2.0, 0.0, 0.5, 0.0]),
            smooth=False,
        ),
    )


def _extrema():
    return (
        *_binary(),
        _case(
            "ties", np.array([-0.5, 0.2, 0.4]), np.array([-0.5, 0.7, 0.3]), smooth=False
        ),
    )


def _comparisons():
    return (
        *_binary(),
        _case("ties", np.array([0.0, -0.5, 0.2]), np.array([0.0, 0.7, 0.2])),
    )


def _logical_binary():
    return (
        _case(
            "same-shape",
            np.array([[0.0, -2.0, 0.0], [1.0, 0.0, -2.0]]),
            np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 3.0]]),
        ),
        _case("broadcast", np.array([[0.0], [-2.0]]), np.array([0.0, 3.0, -2.0])),
        _case("scalar", np.array(-1.0), np.array(0.0)),
        _case("empty", np.empty((2, 0)), np.empty((1, 0))),
        _case("bool", np.array([True, False]), np.array([False, True])),
    )


def _logical_unary():
    return tuple(_case(case.name, case.args[0]) for case in _logical_binary())


def _where():
    return (
        _case(
            "same-shape",
            np.array([[True, False], [False, True]]),
            np.array([[0.4, 0.9], [1.2, -0.8]]),
            np.array([[1.0, 2.0], [3.0, 4.0]]),
        ),
        _case(
            "broadcast",
            np.array([[True], [False]]),
            np.array([0.4, 0.9, -0.2]),
            np.array([[1.0], [2.0]]),
        ),
        _case("scalar", np.array(True), np.array(0.4), np.array(-0.2)),
        _case(
            "empty", np.empty((2, 0), dtype=bool), np.empty((2, 0)), np.empty((1, 0))
        ),
    )


def _clipping():
    return (
        *(_case(case.name, *case.args, -0.7, 0.9) for case in _unary()),
        _case("alternate-bounds", np.array([0.1, 0.4, 0.8]), 0.2, 0.6),
        _case("lower-only", np.array([-0.9, 0.1, 0.8]), -0.5, None),
        _case("upper-only", np.array([-0.9, 0.1, 0.8]), None, 0.5),
        _case("at-bounds", np.array([-0.5, 0.2, 0.5]), -0.5, 0.5, smooth=False),
    )


def _unary_callback():
    return tuple(
        _case(
            case.name,
            *case.args,
            lambda x: x * x,
            lambda grad, x: (2 * x * grad,),
            "square",
        )
        for case in _unary()
    )


def _binary_callback():
    return tuple(
        _case(
            case.name,
            *case.args,
            lambda a, b: a + 2 * b,
            lambda grad, a, b: (grad, 2 * grad),
            "weighted_sum",
        )
        for case in _binary()
    )


_A = (
    OpSpec("unary_op", "A", None, _unary_callback, (0,)),
    OpSpec("elementwise_op", "A", None, _binary_callback, (0, 1)),
    OpSpec("exp", "A", torch.exp, _unary, (0,)),
    OpSpec("log", "A", torch.log, _positive_unary, (0,)),
    OpSpec("sqrt", "A", torch.sqrt, _positive_unary, (0,)),
    OpSpec("tanh", "A", torch.tanh, _unary, (0,)),
    OpSpec("abs", "A", torch.abs, _unary, (0,)),
    OpSpec("neg", "A", torch.neg, _unary, (0,)),
    OpSpec("clip", "A", torch.clamp, _clipping, (0,)),
    OpSpec("erf", "A", torch.erf, _unary, (0,)),
    OpSpec("erfc", "A", torch.erfc, _unary, (0,)),
    OpSpec("add", "A", torch.add, _binary, (0, 1)),
    OpSpec("subtract", "A", torch.sub, _binary, (0, 1)),
    OpSpec("multiply", "A", torch.mul, _binary, (0, 1)),
    OpSpec("divide", "A", torch.div, _binary, (0, 1)),
    OpSpec("power", "A", torch.pow, _powers, (0, 1)),
    OpSpec("maximum", "A", torch.maximum, _extrema, (0, 1)),
    OpSpec("minimum", "A", torch.minimum, _extrema, (0, 1)),
    OpSpec("where", "A", torch.where, _where, (1, 2)),
    OpSpec("eq", "A", torch.eq, _comparisons),
    OpSpec("ne", "A", torch.ne, _comparisons),
    OpSpec("lt", "A", torch.lt, _comparisons),
    OpSpec("le", "A", torch.le, _comparisons),
    OpSpec("gt", "A", torch.gt, _comparisons),
    OpSpec("ge", "A", torch.ge, _comparisons),
    OpSpec("logical_and", "A", torch.logical_and, _logical_binary),
    OpSpec("logical_or", "A", torch.logical_or, _logical_binary),
    OpSpec("logical_xor", "A", torch.logical_xor, _logical_binary),
    OpSpec("logical_not", "A", torch.logical_not, _logical_unary),
)


_MATRIX = np.array([[1.2, -0.4, 0.6], [0.3, 1.5, -0.8]])
_SQUARE = np.array([[2.0, 0.4], [0.3, 1.5]])
_VECTOR = np.array([0.3, 0.8])
_IMAGE = np.arange(12.0).reshape(1, 1, 3, 4) / 10
_IMAGE_SHAPE = _IMAGE.shape
_KERNEL = (2, 2)
_COLS = np.arange(24.0).reshape(4, 6) / 10
_TRANSPOSE_OUTPUT = (1, 1, 4, 5)
_TRANSPOSE_COLS = np.arange(48.0).reshape(4, 12) / 10


_B = (
    OpSpec("sum", "B", torch.sum, _example(_MATRIX), (0,)),
    OpSpec("cumsum", "B", torch.cumsum, _example(_MATRIX), (0,)),
    OpSpec("mean", "B", torch.mean, _example(_MATRIX), (0,)),
    OpSpec("max", "B", torch.amax, _example(_MATRIX), (0,)),
    OpSpec("min", "B", torch.amin, _example(_MATRIX), (0,)),
    OpSpec("argmax", "B", torch.argmax, _example(_MATRIX)),
    OpSpec("argmin", "B", torch.argmin, _example(_MATRIX)),
    OpSpec("var", "B", torch.var, _example(_MATRIX), (0,)),
    OpSpec("std", "B", torch.std, _example(_MATRIX), (0,)),
    OpSpec("logsumexp", "B", torch.logsumexp, _example(_MATRIX), (0,)),
    OpSpec("norm", "B", torch.linalg.vector_norm, _example(_MATRIX), (0,)),
    OpSpec("l2_normalize", "B", F.normalize, _example(_MATRIX), (0,)),
    OpSpec("normalize", "B", None, _example(_MATRIX), (0,)),
    OpSpec("normalize_absmax", "B", None, _example(_MATRIX), (0,)),
    OpSpec("renorm", "B", torch.renorm, _example(_MATRIX), (0,)),
    OpSpec("flatten", "B", torch.flatten, _example(_MATRIX), (0,)),
    OpSpec("transpose", "B", torch.permute, _example(_MATRIX), (0,)),
    OpSpec("reshape", "B", torch.reshape, _example(_MATRIX, (3, 2)), (0,)),
    OpSpec("pad", "B", F.pad, _example(_MATRIX, ((1, 0), (0, 2))), (0,)),
    OpSpec("concatenate", "B", torch.cat, _example([_MATRIX, _MATRIX + 1]), (0,)),
    OpSpec("stack", "B", torch.stack, _example([_MATRIX, _MATRIX + 1]), (0,)),
    OpSpec("split", "B", torch.tensor_split, _example(_MATRIX, 2), (0,)),
    OpSpec("squeeze", "B", torch.squeeze, _example(_MATRIX[None]), (0,)),
    OpSpec("unsqueeze", "B", torch.unsqueeze, _example(_MATRIX, -1), (0,)),
    OpSpec("slice", "B", None, _example(_MATRIX, (slice(None), slice(1, 3))), (0,)),
    OpSpec("flip", "B", torch.flip, _example(_MATRIX), (0,)),
    OpSpec("roll", "B", torch.roll, _example(_MATRIX, 1), (0,)),
    OpSpec("repeat", "B", torch.repeat_interleave, _example(_MATRIX, 2), (0,)),
    OpSpec("tile", "B", torch.tile, _example(_MATRIX, (2, 1)), (0,)),
    OpSpec("tril", "B", torch.tril, _example(_MATRIX), (0,)),
    OpSpec("expand", "B", torch.Tensor.expand, _example(_MATRIX[:1], (2, 3)), (0,)),
    OpSpec("sort", "B", torch.sort, _example(_MATRIX), (0,)),
    OpSpec(
        "searchsorted",
        "B",
        torch.searchsorted,
        _example(np.array([0.0, 1.0, 2.0]), _VECTOR),
    ),
    OpSpec(
        "gather",
        "B",
        torch.gather,
        _example(_MATRIX, 1, np.array([[0, 2], [1, 1]])),
        (0,),
    ),
    OpSpec(
        "scatter",
        "B",
        torch.scatter,
        _example(_MATRIX, 1, np.array([[0, 2], [1, 2]]), _SQUARE),
        (0, 3),
    ),
)


def _matmul():
    return (
        _case("matrix", _MATRIX, _MATRIX.T),
        _case("broadcast", np.stack([_MATRIX, _MATRIX + 1]), _MATRIX.T[None]),
    )


_C = (
    OpSpec("matmul", "C", torch.matmul, _matmul, (0, 1)),
    OpSpec("dot", "C", torch.dot, _example(_VECTOR, _VECTOR + 1), (0, 1)),
    OpSpec("inv", "C", torch.linalg.inv, _example(_SQUARE), (0,)),
    OpSpec("det", "C", torch.linalg.det, _example(_SQUARE), (0,)),
    OpSpec("trace", "C", torch.trace, _example(_SQUARE), (0,)),
    OpSpec(
        "einsum", "C", torch.einsum, _example("ij,jk->ik", _MATRIX, _MATRIX.T), (1, 2)
    ),
    OpSpec("svd", "C", torch.linalg.svd, _example(_MATRIX), (0,)),
    OpSpec("solve", "C", torch.linalg.solve, _example(_SQUARE, _VECTOR), (0, 1)),
    OpSpec("im2col", "C", F.unfold, _example(_IMAGE, _KERNEL, 1), (0,)),
    OpSpec("col2im", "C", F.fold, _example(_COLS, _IMAGE_SHAPE, _KERNEL, 1), (0,)),
    OpSpec(
        "im2col_transpose_flat",
        "C",
        None,
        _example(_IMAGE, _KERNEL, 1, _TRANSPOSE_OUTPUT),
        (0,),
    ),
    OpSpec(
        "col2im_transpose_gather",
        "C",
        None,
        _example(_TRANSPOSE_COLS, _IMAGE_SHAPE, _KERNEL, 1, _TRANSPOSE_OUTPUT),
        (0,),
    ),
    OpSpec("avg_pool2d", "C", F.avg_pool2d, _example(_IMAGE, 2, 1, 0), (0,)),
    OpSpec("upsample", "C", F.interpolate, _example(_IMAGE), (0,)),
)


_LABELS = np.array([0, 2])
_TARGET = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
_PROBS = np.array([[0.3, 0.6, 0.1], [0.5, 0.2, 0.3]])
_BOX = np.array([[0.0, 0.0, 1.8, 2.2]])
_BOXES = np.array([[0.3, -0.2, 2.1, 1.8], [-0.4, 0.4, 1.2, 2.5]])


_D = (
    OpSpec("dispatch_amp", "D", None, _example("identity", lambda a: a, _MATRIX), (2,)),
    OpSpec("zeros", "D", torch.zeros, _example((2, 3))),
    OpSpec("zeros_like", "D", torch.zeros_like, _example(_MATRIX)),
    OpSpec("ones", "D", torch.ones, _example((2, 3))),
    OpSpec("ones_like", "D", torch.ones_like, _example(_MATRIX)),
    OpSpec("full", "D", torch.full, _example((2, 3), 0.25)),
    OpSpec("full_like", "D", torch.full_like, _example(_MATRIX, 0.25)),
    OpSpec("arange", "D", torch.arange, _example(1, 5, 2)),
    OpSpec("eye", "D", torch.eye, _example(2, 3)),
    OpSpec("random_normal", "D", torch.randn, _example((2, 3))),
    OpSpec("random_uniform", "D", torch.Tensor.uniform_, _example((2, 3))),
    OpSpec("relu", "D", torch.relu, _unary, (0,)),
    OpSpec("sigmoid", "D", torch.sigmoid, _unary, (0,)),
    OpSpec("softmax", "D", F.softmax, _example(_MATRIX), (0,)),
    OpSpec("log_softmax", "D", F.log_softmax, _example(_MATRIX), (0,)),
    OpSpec("log_sigmoid", "D", F.logsigmoid, _unary, (0,)),
    OpSpec("mean_absolute_error", "D", F.l1_loss, _example(_MATRIX, _TARGET), (0, 1)),
    OpSpec("mean_squared_error", "D", F.mse_loss, _example(_MATRIX, _TARGET), (0, 1)),
    OpSpec("nll_loss", "D", F.nll_loss, _example(np.log(_PROBS), _LABELS), (0,)),
    OpSpec("cross_entropy", "D", F.cross_entropy, _example(_MATRIX, _LABELS), (0,)),
    OpSpec(
        "binary_cross_entropy",
        "D",
        F.binary_cross_entropy,
        _example(_PROBS, _TARGET),
        (0, 1),
    ),
    OpSpec(
        "binary_cross_entropy_with_logits",
        "D",
        F.binary_cross_entropy_with_logits,
        _example(_MATRIX, _TARGET),
        (0, 1),
    ),
    OpSpec("dice", "D", None, _example(_PROBS, _TARGET), (0, 1)),
    OpSpec("binary_cross_entropy_dice", "D", None, _example(_PROBS, _TARGET), (0, 1)),
    OpSpec(
        "cosine_similarity",
        "D",
        F.cosine_similarity,
        _example(_MATRIX, _TARGET),
        (0, 1),
    ),
    OpSpec("focal", "D", None, _example(_MATRIX, _TARGET), (0, 1)),
    OpSpec("huber", "D", F.huber_loss, _example(_MATRIX, _TARGET), (0, 1)),
    OpSpec("kl_divergence", "D", F.kl_div, _example(_PROBS, _PROBS[:, ::-1]), (0, 1)),
    OpSpec(
        "triplet",
        "D",
        F.triplet_margin_loss,
        _example(_MATRIX, _MATRIX + 0.2, _MATRIX[:, ::-1]),
        (0, 1, 2),
    ),
    OpSpec("bbox_iou", "D", None, _example(_BOX, _BOXES), (0, 1)),
    OpSpec("iou_loss", "D", None, _example(_BOX, _BOXES), (0, 1)),
    OpSpec("dropout", "D", F.dropout, _example(_MATRIX, 0.75), (0,)),
    OpSpec("multinomial", "D", torch.multinomial, _example(_PROBS)),
)


OPS = (*_A, *_B, *_C, *_D)
