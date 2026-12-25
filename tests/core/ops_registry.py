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


def _angles():
    # Zero, a zero of the derivative and arguments of many periods, where only the phase counts.
    return (
        *_unary(),
        _case("large", np.array([0.0, np.pi / 2, -100.3, 2000.7]), smooth=False),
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
    OpSpec("sin", "A", torch.sin, _angles, (0,)),
    OpSpec("cos", "A", torch.cos, _angles, (0,)),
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
_PATCH_IMAGES = np.concatenate([_IMAGE, _IMAGE + 1.2])
_IMAGE_SHAPE = _PATCH_IMAGES.shape
_KERNEL = (2, 2)
_COLS = np.arange(48.0).reshape(4, 12) / 10
_TRANSPOSE_OUTPUT = (2, 1, 4, 5)
_TRANSPOSE_COLS = np.arange(96.0).reshape(4, 24) / 10


_CUBE = np.array([_MATRIX, _MATRIX + 1.7])
_SINGLETONS = _MATRIX[None, ..., None]
_INDEX = np.array([[0, 2], [1, 2]])


def _reductions():
    return (
        _case("default", _MATRIX),
        _case("axis", _CUBE, axis=-2),
        _case("axes-keepdims", _CUBE, axis=(0, -1), keepdims=True),
        _case("all-keepdims", _MATRIX, keepdims=True),
        _case("scalar", np.array(0.7), axis=0),
        _case("scalar-negative-axis", np.array(0.7), axis=-1),
    )


def _extremum_reductions():
    return (
        *_reductions(),
        _case("ties", np.array([[1.0, 1.0, -1.0, -1.0]]), axis=1, smooth=False),
        _case("empty", np.empty((0, 3)), axis=1),
    )


def _arg_reductions():
    return (
        _case("default", _MATRIX),
        _case("axis", _MATRIX, axis=-2),
        _case("ties", np.array([[1.0, 1.0, -1.0, -1.0]]), axis=-1),
        _case("scalar", np.array(0.7), axis=0),
    )


_B = (
    OpSpec(
        "sum",
        "B",
        torch.sum,
        lambda: (
            *_reductions(),
            _case("empty", np.empty((2, 0)), axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "cumsum",
        "B",
        torch.cumsum,
        lambda: (
            _case("default", _MATRIX),
            _case("axis", _CUBE, axis=1),
            _case("scalar", np.array(0.7), axis=0),
            _case("flattened", _MATRIX, axis=None),
            _case("empty", np.empty((2, 0))),
        ),
        (0,),
    ),
    OpSpec(
        "mean",
        "B",
        torch.mean,
        lambda: (*_reductions(), _case("empty", np.empty((0, 3)), axis=1)),
        (0,),
    ),
    OpSpec("max", "B", torch.amax, _extremum_reductions, (0,)),
    OpSpec("min", "B", torch.amin, _extremum_reductions, (0,)),
    OpSpec("argmax", "B", torch.argmax, _arg_reductions),
    OpSpec("argmin", "B", torch.argmin, _arg_reductions),
    OpSpec(
        "var",
        "B",
        torch.var,
        lambda: (
            *_reductions(),
            _case("singleton-axis", _MATRIX[..., None], axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "std",
        "B",
        torch.std,
        lambda: (
            *_reductions(),
            _case("epsilon", _MATRIX, axis=1, keepdims=True, eps=0.25),
            _case("singleton-axis", _MATRIX[..., None], axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "logsumexp",
        "B",
        torch.logsumexp,
        lambda: (
            *_reductions(),
            _case("large-values", _MATRIX + 1000, axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "norm",
        "B",
        torch.linalg.vector_norm,
        lambda: (
            *_reductions(),
            _case("l1", _MATRIX, ord=1, axis=-1, eps=0.0),
            _case("linf", _CUBE, ord=float("inf"), axis=(0, -1), eps=0.0),
            _case("l3", _CUBE, ord=3, axis=1),
            _case("negative-order", _MATRIX, ord=-1, axis=-1),
            _case("min-magnitude", _MATRIX, ord=-float("inf"), axis=0),
            _case("empty", np.empty((2, 0)), axis=-1),
            _case(
                "epsilon",
                np.stack([np.zeros(3), _MATRIX[0]]),
                axis=-1,
                keepdims=True,
                eps=0.25,
            ),
        ),
        (0,),
    ),
    OpSpec(
        "l2_normalize",
        "B",
        None,
        lambda: (
            _case("default", _MATRIX),
            _case("axis", _CUBE, axis=1),
            _case("epsilon", _MATRIX, axis=0, eps=0.25),
        ),
        (0,),
    ),
    OpSpec(
        "normalize",
        "B",
        None,
        lambda: (
            _case("default", _MATRIX),
            _case("axis", _CUBE, axis=-2),
            _case("axes-epsilon", _CUBE, axis=(0, -1), epsilon=0.25),
            _case("scalar", np.array(0.7), axis=0, epsilon=0.25),
        ),
        (0,),
    ),
    OpSpec(
        "normalize_absmax",
        "B",
        None,
        lambda: (
            _case("default", _MATRIX),
            _case("negative-peak", np.array([-3.0, 1.0, 2.0])),
            _case("zeros", np.zeros(3), smooth=False),
        ),
        (0,),
    ),
    OpSpec(
        "renorm",
        "B",
        torch.renorm,
        lambda: (
            # The last column has a norm of exactly maxnorm, where the gradient jumps.
            _case("default", _MATRIX, smooth=False),
            _case("clipping", _MATRIX * [1.0, 1.0, 1.1]),
            _case("l1-axis-limit", _CUBE, p=1.0, dim=1, maxnorm=1.3),
            _case("no-clipping", _MATRIX, p=3.0, dim=-1, maxnorm=5.0),
        ),
        (0,),
    ),
    OpSpec(
        "flatten",
        "B",
        torch.flatten,
        lambda: (
            _case("default", _CUBE),
            _case("range", _CUBE, start_dim=-3, end_dim=1),
            _case("scalar", np.array(0.7)),
            _case("empty", np.empty((2, 0, 3)), start_dim=1),
        ),
        (0,),
    ),
    OpSpec(
        "transpose",
        "B",
        torch.permute,
        lambda: (
            _case("default", _CUBE),
            _case("permutation", _CUBE, axes=(1, 2, 0)),
            _case("negative-axes", _CUBE, axes=(-1, 0, 1)),
        ),
        (0,),
    ),
    OpSpec(
        "reshape",
        "B",
        torch.reshape,
        lambda: (
            _case("default", _MATRIX, (3, 2)),
            _case("inferred", _MATRIX.T, (-1, 2, 1)),
            _case("scalar", np.array([0.7]), ()),
            _case("empty", np.empty((2, 0)), (0, 3)),
        ),
        (0,),
    ),
    OpSpec(
        "pad",
        "B",
        F.pad,
        lambda: (
            _case("default", _MATRIX, ((1, 0), (0, 2))),
            _case("constant", _MATRIX, ((0, 1), (2, 1)), constant_values=-0.75),
            _case("reflect", _CUBE, ((0, 0), (1, 0), (1, 1)), mode="reflect"),
            _case("edge", _CUBE, ((0, 0), (0, 1), (2, 0)), mode="edge"),
            _case("wrap", _CUBE, ((0, 0), (1, 0), (2, 1)), mode="wrap"),
            _case("symmetric", _CUBE, ((0, 1), (1, 0), (2, 3)), mode="symmetric"),
        ),
        (0,),
    ),
    OpSpec(
        "concatenate",
        "B",
        torch.cat,
        lambda: (
            _case("default", [_MATRIX, _MATRIX[:1] + 1]),
            _case("axis", [_MATRIX, _MATRIX[:, :1] + 1], axis=-1),
            _case("empty-segment", [_MATRIX, np.empty((2, 0)), _MATRIX], axis=1),
        ),
        (0,),
    ),
    OpSpec(
        "stack",
        "B",
        torch.stack,
        lambda: (
            _case("default", [_MATRIX, _MATRIX + 1]),
            _case("axis", [_MATRIX, _MATRIX + 1, _MATRIX - 1], axis=-1),
            _case("scalars", [np.array(0.7), np.array(-1.1)]),
        ),
        (0,),
    ),
    OpSpec(
        "split",
        "B",
        torch.tensor_split,
        lambda: (
            _case("default", _MATRIX, 2),
            _case("uneven", _CUBE, 2, axis=-1),
            _case("indices", _CUBE, [0, 1, 2], axis=1),
            _case("overlapping", _MATRIX, [2, -2], axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "squeeze",
        "B",
        torch.squeeze,
        lambda: (
            _case("default", _SINGLETONS),
            _case("axis", _MATRIX[None], axis=0),
            _case("negative-axis", _MATRIX[..., None], axis=-1),
            _case("axes", _SINGLETONS, axis=(0, -1)),
        ),
        (0,),
    ),
    OpSpec(
        "unsqueeze",
        "B",
        torch.unsqueeze,
        lambda: (
            _case("leading-axis", _MATRIX, 0),
            _case("trailing-axis", _MATRIX, axis=-1),
            _case("scalar", np.array(0.7), 0),
        ),
        (0,),
    ),
    OpSpec(
        "expand_dims",
        "B",
        torch.unsqueeze,
        lambda: (
            _case("leading-axis", _MATRIX, 0),
            _case("trailing-axis", _MATRIX, axis=-1),
            _case("axes", _MATRIX, axis=[1, 0]),
        ),
        (0,),
    ),
    OpSpec(
        "slice",
        "B",
        None,
        lambda: (
            _case("step-ellipsis", _CUBE, (Ellipsis, slice(None, None, 2))),
            _case("reverse", _MATRIX, (slice(None), slice(None, None, -1))),
            _case("empty", _MATRIX, slice(1, 1)),
            _case("scalar-output", _MATRIX, (1, -1)),
            _case("mask", _MATRIX, np.array([True, False])),
            _case("repeated-indices", _MATRIX, (slice(None), np.array([1, 1, 0]))),
            _case(
                "broadcast-indices", _MATRIX, (np.array([[0], [1]]), np.array([0, 2]))
            ),
        ),
        (0,),
    ),
    OpSpec(
        "flip",
        "B",
        torch.flip,
        lambda: (
            _case("default", _MATRIX),
            _case("axis", _CUBE, axis=-1),
            _case("axes", _CUBE, axis=(0, 2)),
        ),
        (0,),
    ),
    OpSpec(
        "roll",
        "B",
        torch.roll,
        lambda: (
            _case("default", _MATRIX, 1),
            _case("axis", _MATRIX, -4, axis=-1),
            _case("axes", _CUBE, (1, -2), axis=(0, -1)),
        ),
        (0,),
    ),
    OpSpec(
        "repeat",
        "B",
        torch.repeat_interleave,
        lambda: (
            _case("default", _MATRIX, 2),
            _case("vector", _VECTOR, 3),
            _case("axis", _MATRIX, 2, axis=-1),
            _case("zero-repeats", _MATRIX, 0, axis=1),
            _case("counts", _MATRIX, [1, 0, 3], axis=-1),
        ),
        (0,),
    ),
    OpSpec(
        "tile",
        "B",
        torch.tile,
        lambda: (
            _case("rows", _MATRIX, (2, 1)),
            _case("columns", _MATRIX, (1, 2)),
            _case("short-reps", _MATRIX, (2,)),
            _case("leading-axis", _VECTOR, (2, 1)),
        ),
        (0,),
    ),
    OpSpec(
        "tril",
        "B",
        torch.tril,
        lambda: (
            _case("default", _MATRIX),
            _case("upper-diagonal", _CUBE, k=1),
            _case("lower-diagonal", _CUBE, k=-1),
        ),
        (0,),
    ),
    OpSpec(
        "expand",
        "B",
        torch.broadcast_to,
        lambda: (
            _case("singleton-axis", _MATRIX[:1], (2, 3)),
            _case("leading-axis", _MATRIX[:, :1], (3, 2, 4)),
            _case("scalar", np.array(0.7), (2, 3)),
            _case("empty-axis", _MATRIX[:, :1], (2, 0)),
        ),
        (0,),
    ),
    OpSpec(
        "sort",
        "B",
        torch.sort,
        lambda: (
            _case("default", _MATRIX),
            _case("descending", _MATRIX, descending=True),
            _case("descending-nonlast", _MATRIX, dim=0, descending=True),
            _case("axis", _CUBE, dim=-2),
        ),
        (0,),
    ),
    OpSpec(
        "searchsorted",
        "B",
        torch.searchsorted,
        lambda: (
            _case(
                "default", np.array([0.0, 1.0, 1.0, 2.0]), np.array([-1.0, 1.0, 3.0])
            ),
            _case("right", np.array([0.0, 1.0, 1.0, 2.0]), _CUBE, side="right"),
            _case(
                "flatten-sequence", np.array([[0.0, 1.0], [1.0, 2.0]]), np.array(1.0)
            ),
        ),
    ),
    OpSpec(
        "gather",
        "B",
        torch.gather,
        lambda: (
            _case("repeated-indices", _MATRIX, 1, np.array([[0, 2], [1, 1]])),
            _case("axis", _MATRIX, -2, np.array([[1, 0, 1]])),
            _case("broadcast", _MATRIX[:1], -1, _INDEX),
            _case("flattened", _MATRIX, None, np.array([0, 4, 4])),
            _case("empty", _MATRIX, 1, np.empty((2, 0), dtype=np.int64)),
        ),
        (0,),
    ),
    OpSpec(
        "scatter",
        "B",
        torch.scatter,
        lambda: (
            _case("default", _MATRIX, 1, _INDEX, _SQUARE),
            _case("axis", _MATRIX, -2, np.array([[1, 0, 1]]), _MATRIX[:1]),
            _case("broadcast", _MATRIX, -1, _INDEX, _SQUARE[:1]),
            _case(
                "empty", _MATRIX, 1, np.empty((2, 0), dtype=np.int64), _MATRIX[:, :0]
            ),
        ),
        (0, 3),
    ),
)


def _matmul():
    return (
        _case("matrix", _MATRIX, _MATRIX.T),
        _case("broadcast", np.stack([_MATRIX, _MATRIX + 1]), _MATRIX.T[None]),
        _case("vectors", _VECTOR, _VECTOR + 1),
        _case("vector-matrix", _VECTOR, _MATRIX),
        _case("matrix-vector", _MATRIX.T, _VECTOR),
        _case("vector-batch", _VECTOR, _CUBE),
        _case("batch-vector", _CUBE.transpose(0, 2, 1), _VECTOR),
        _case("batch", _CUBE, _CUBE.transpose(0, 2, 1)),
        _case("shared-weight", _CUBE, _MATRIX.T),
        _case("cross-broadcast", _CUBE[:, None], _CUBE.transpose(0, 2, 1)[None]),
        _case("empty-inner", np.empty((2, 0)), np.empty((0, 3))),
    )


_SQUARES = np.stack([_SQUARE, _SQUARE.T, _SQUARE + np.eye(2)])


def _square_matrices():
    return (
        _case("default", _SQUARE),
        _case("singleton", np.array([[-2.0]])),
        _case("batch", _SQUARES),
    )


def _patches(*, fold=False, transpose=False):
    # Each pair describes the same linear map and its adjoint. Supply independent
    # column values for fold so overlapping windows need to add distinct terms.
    rng = np.random.default_rng(42)
    if transpose:
        cases = [
            _case(
                "default", _TRANSPOSE_COLS, _IMAGE_SHAPE, _KERNEL, 1, _TRANSPOSE_OUTPUT
            )
            if fold
            else _case("default", _PATCH_IMAGES, _KERNEL, 1, _TRANSPOSE_OUTPUT)
        ]
    else:
        cases = [
            _case("default", _COLS, _IMAGE_SHAPE, _KERNEL, 1)
            if fold
            else _case("default", _PATCH_IMAGES, _KERNEL, 1)
        ]

    # Distinct samples expose the order of the batch and grid axes in columns.
    batch = 2
    for name, grid, kernel, stride, dilation, padding, output_padding in (
        ("1d", (3,), 2, 2, 2, 1, 0),
        ("tuple-1d", (2,), (3,), 1, 1, 1, 0),
        ("2d", (2, 2), (2, 2), (1, 2), (2, 1), (1, 0), 0),
        ("rectangular", (2, 2), (1, 3), (2, 1), (1, 1), (0, 1), 0),
        ("3d", (2, 1, 2), (2, 1, 2), (2, 1, 1), (1, 1, 2), (0, 0, 1), 0),
        ("output-padding-1d", (3,), 3, 2, 1, 1, 1),
        ("output-padding-2d", (2, 2), (2, 3), (1, 2), 1, (0, 1), (0, 1)),
        # On the last axis output_padding == stride < dilation. The extra
        # output position must not add another input position in backward.
        ("output-padding-3d", (2, 1, 2), (2, 1, 2), 1, (1, 1, 2), 0, (0, 0, 1)),
    ):
        if output_padding and not transpose:
            continue
        size = (np.array(grid) - 1) * stride + (np.array(kernel) - 1) * dilation + 1
        if transpose:
            size += output_padding - 2 * np.array(padding)
        image = (batch, 2, *map(int, size))
        patches = (batch, 2, *grid)
        kwargs = dict(dilation=dilation, groups=2)
        if transpose:
            kwargs["padding"] = padding
        args = (kernel, stride, image) if transpose else (kernel, stride)
        shape = patches if transpose else image
        if fold:
            rows = 2 * int(np.prod(kernel))
            cols = rng.standard_normal((rows, batch * int(np.prod(grid))))
            cases.append(_case(name, cols, shape, *args, **kwargs))
        else:
            cases.append(_case(name, rng.standard_normal(shape), *args, **kwargs))
    if not fold and not transpose:
        # im2col stays linear. Only max pooling on these windows has ties.
        ties = np.array([[[[2.0, 2.0, -1.0], [2.0, 0.0, 2.0]]]])
        cases.append(_case("ties", np.concatenate([ties, ties + 1]), _KERNEL, 1))
    return tuple(cases)


_C = (
    OpSpec("matmul", "C", torch.matmul, _matmul, (0, 1)),
    OpSpec(
        "dot",
        "C",
        torch.dot,
        lambda: (
            _case("default", _VECTOR, _VECTOR + 1),
            _case("scalar", np.array(0.5), _MATRIX),
            _case("matrix", _MATRIX, _MATRIX.T),
            _case("higher-rank", _CUBE, _CUBE.transpose(0, 2, 1)),
        ),
        (0, 1),
    ),
    OpSpec("inv", "C", torch.linalg.inv, _square_matrices, (0,)),
    OpSpec(
        "det",
        "C",
        torch.linalg.det,
        lambda: (*_square_matrices(), _case("singular", np.diag([2.0, 0.0]))),
        (0,),
    ),
    OpSpec(
        "trace",
        "C",
        torch.trace,
        lambda: (
            _case("default", _SQUARE),
            _case("singleton", np.array([[0.5]])),
            _case("wide", _MATRIX),
            _case("tall", _MATRIX.T),
        ),
        (0,),
    ),
    OpSpec(
        "einsum",
        "C",
        torch.einsum,
        lambda: (
            _case("default", "ij,jk->ik", _MATRIX, _MATRIX.T),
            _case("implicit", "ij,jk", _MATRIX, _MATRIX.T),
            _case("scalar", "ij,ij->", _MATRIX, _MATRIX + 1),
            _case("repeated", "ii,j->ij", _SQUARE, _VECTOR),
            _case("reduction", "ij,k->ik", _MATRIX, _VECTOR),
            _case("broadcast", "...ij,...jk->...ik", _CUBE, _MATRIX.T[None]),
        ),
        (1, 2),
    ),
    OpSpec(
        "svd",
        "C",
        torch.linalg.svd,
        lambda: (
            _case("default", _MATRIX),
            _case("square", _SQUARE),
            _case("full", _MATRIX.T, full_matrices=True),
            _case("batch", _CUBE, full_matrices=False),
        ),
        (0,),
    ),
    OpSpec(
        "solve",
        "C",
        torch.linalg.solve,
        lambda: (
            _case("default", _SQUARE, _VECTOR),
            _case("matrix", _SQUARE, _MATRIX),
            _case("column", _SQUARE, _VECTOR[:, None]),
            _case("singleton", np.array([[2.0]]), np.array([0.5])),
            _case("batch-matrix", _SQUARES, np.stack([_MATRIX, -_MATRIX, _MATRIX + 1])),
            _case("batch-vector", _SQUARES, _MATRIX.T),
            _case("shared-matrix", _SQUARE, _CUBE),
            _case("shared-rhs", _SQUARES, _MATRIX),
            _case("shared-vector", _SQUARES, _VECTOR),
            # (2, 2) fits both a batch of vectors and one shared matrix.
            # Like PyTorch, the exact match to a.shape[:-1] selects vectors.
            _case("ambiguous-vector", _SQUARES[:2], _SQUARE),
            # Batches (3, 1) and (1, 2) expand both operands along unit axes.
            _case(
                "broadcast-both",
                _SQUARES[:, None],
                np.stack([_MATRIX, -_MATRIX])[None],
            ),
        ),
        (0, 1),
    ),
    OpSpec("im2col", "C", F.unfold, _patches, (0,)),
    OpSpec("col2im", "C", F.fold, lambda: _patches(fold=True), (0,)),
    OpSpec(
        "im2col_transpose_flat",
        "C",
        None,
        lambda: _patches(transpose=True),
        (0,),
    ),
    OpSpec(
        "col2im_transpose_gather",
        "C",
        F.fold,
        lambda: _patches(fold=True, transpose=True),
        (0,),
    ),
    OpSpec(
        "avg_pool2d",
        "C",
        F.avg_pool2d,
        lambda: (
            _case("default", _IMAGE, 2, 1, 0),
            _case("padding", _IMAGE, 3, 2, 1),
            _case("channels", np.stack([_IMAGE[0], _IMAGE[0] + 2], axis=1), 2, 2, 0),
            _case("unit", _IMAGE, 1, 1, 0),
            # Two samples and channels expose the order of both axes in columns.
            _case(
                "batch",
                np.concatenate([_PATCH_IMAGES, -_PATCH_IMAGES], axis=1),
                2,
                1,
                0,
            ),
        ),
        (0,),
    ),
    OpSpec(
        "upsample",
        "C",
        F.interpolate,
        lambda: (
            _case("default", _IMAGE),
            _case("half-pixel", _IMAGE, scale_factor=3, align_corners=False),
            _case("singleton", _IMAGE[:, :, :1], align_corners=True),
            _case("nearest", _IMAGE, mode="nearest"),
            _case("unit", _IMAGE, mode="nearest", scale_factor=1, align_corners=False),
        ),
        (0,),
    ),
)


_LABELS = np.array([0, 2])
_TARGET = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
_PROBS = np.array([[0.3, 0.6, 0.1], [0.5, 0.2, 0.3]])
_BOX = np.array([[0.0, 0.0, 1.8, 2.2]])
_BOXES = np.array([[0.3, -0.2, 2.1, 1.8], [-0.4, 0.4, 1.2, 2.5]])
_SPATIAL_LABELS = np.array([[0, 1, 0], [1, 0, 1]])
_SPATIAL_LOGITS = np.stack([_MATRIX, -_MATRIX + 0.2], axis=1)
_EXTREME = np.array([[-1000.0, -80.0, 0.0], [80.0, 1000.0, -0.5]])
_SHIFTED_LOGITS = _MATRIX + np.array([[1000.0], [-1000.0]])


def _scaled(a, scale=2.0):
    return a * scale


def _creation(*args, like=False):
    edge = np.empty((0, 3)) if like else (0, 3)
    return lambda: (_case("default", *args), _case("empty", edge, *args[1:]))


def _probability_loss():
    return (
        _case("default", _PROBS, _TARGET),
        _case("broadcast-labels", _PROBS, np.array([0.0, 1.0])),
        _case(
            "epsilon",
            np.array([[0.1, 0.9, 0.4], [0.2, 0.6, 0.85]]),
            _TARGET,
            epsilon=0.25,
        ),
    )


def _logit_loss():
    return (
        _case("default", _MATRIX, _TARGET),
        _case("broadcast", _MATRIX, _TARGET[:1]),
        _case("extreme", _EXTREME, _TARGET),
    )


def _box_pairs():
    return (
        _case("broadcast", _BOX, _BOXES),
        _case("disjoint", _BOX, _BOXES + 4.0),
        _case("epsilon", _BOX[0], _BOXES[0], eps=0.25),
    )


_D = (
    OpSpec(
        "dispatch_amp",
        "D",
        None,
        lambda: (
            _case("default", "multiply", _scaled, _MATRIX),
            _case("forward-keyword", "multiply", _scaled, _MATRIX, scale=0.5),
        ),
        (2,),
    ),
    OpSpec("zeros", "D", torch.zeros, _creation((2, 3))),
    OpSpec("zeros_like", "D", torch.zeros_like, _creation(_MATRIX, like=True)),
    OpSpec("ones", "D", torch.ones, _creation((2, 3))),
    OpSpec("ones_like", "D", torch.ones_like, _creation(_MATRIX, like=True)),
    OpSpec("full", "D", torch.full, _creation((2, 3), 0.25)),
    OpSpec("full_like", "D", torch.full_like, _creation(_MATRIX, 0.25, like=True)),
    OpSpec(
        "arange",
        "D",
        torch.arange,
        lambda: (_case("default", 4), _case("start", 1, 4), _case("step", 5, 1, -2)),
    ),
    OpSpec(
        "eye",
        "D",
        torch.eye,
        lambda: (_case("default", 2), _case("rectangular", 2, 3), _case("empty", 0)),
    ),
    OpSpec(
        "random_normal",
        "D",
        None,
        lambda: (
            _case("default", (128, 64)),
            _case("scalar", ()),
            _case("empty", (2, 0)),
        ),
    ),
    OpSpec(
        "random_uniform",
        "D",
        None,
        lambda: (
            _case("default", (128, 64)),
            _case("interval", (128, 64), low=2.0, high=5.0),
            # Eight float32 steps wide, so rounding from float64 often reaches high.
            _case("narrow", (128, 64), low=1.0, high=1.0 + 2.0**-20),
            _case("empty", (2, 0)),
        ),
    ),
    OpSpec(
        "relu",
        "D",
        torch.relu,
        lambda: (*_unary(), _case("zero", np.array([-1.0, 0.0, 1.0]), smooth=False)),
        (0,),
    ),
    OpSpec(
        "sigmoid",
        "D",
        torch.sigmoid,
        lambda: (*_unary(), _case("extreme", _EXTREME)),
        (0,),
    ),
    OpSpec(
        "softmax",
        "D",
        F.softmax,
        lambda: (
            _case("default", _MATRIX),
            _case("first-axis", _MATRIX, axis=0),
            _case("negative-axis", _CUBE, axis=-2),
            _case("singleton", _MATRIX[:, :1]),
            _case("large-shift", _SHIFTED_LOGITS),
        ),
        (0,),
    ),
    OpSpec(
        "log_softmax",
        "D",
        F.log_softmax,
        lambda: (
            _case("default", _MATRIX),
            _case("first-axis", _MATRIX, axis=0),
            _case("negative-axis", _CUBE, axis=-2),
            _case("epsilon", _MATRIX, epsilon=0.125),
            _case(
                "epsilon-ties",
                np.array([[1.0, 1.0, 0.0], [2.0, 0.0, 2.0]]),
                epsilon=0.125,
                smooth=False,
            ),
            _case("large-shift", _SHIFTED_LOGITS),
        ),
        (0,),
    ),
    OpSpec(
        "log_sigmoid",
        "D",
        F.logsigmoid,
        lambda: (*_unary(), _case("extreme", _EXTREME)),
        (0,),
    ),
    OpSpec(
        "elu",
        "D",
        F.elu,
        lambda: (
            *_unary(),
            _case("alpha", _MATRIX, alpha=0.4),
            _case("zero", np.array([-1.0, 0.0, 1.0]), smooth=False),
            # The derivative at zero is alpha, which alpha = 1 cannot tell from x > 0.
            _case("zero-alpha", np.array([-1.0, 0.0, 1.0]), alpha=0.4, smooth=False),
        ),
        (0,),
    ),
    OpSpec("stop_gradient", "D", torch.Tensor.detach, _example(_MATRIX)),
    OpSpec(
        "mean_absolute_error",
        "D",
        F.l1_loss,
        lambda: (
            *(case for case in _binary() if case.name != "empty"),
            _case("ties", _MATRIX, _MATRIX.copy(), smooth=False),
        ),
        (0, 1),
    ),
    OpSpec(
        "mean_squared_error",
        "D",
        F.mse_loss,
        lambda: tuple(case for case in _binary() if case.name != "empty"),
        (0, 1),
    ),
    OpSpec(
        "nll_loss",
        "D",
        F.nll_loss,
        lambda: (
            _case("default", np.log(_PROBS), _LABELS),
            _case(
                "spatial",
                _SPATIAL_LOGITS
                - np.logaddexp.reduce(_SPATIAL_LOGITS, axis=1, keepdims=True),
                _SPATIAL_LABELS,
            ),
        ),
        (0,),
    ),
    OpSpec(
        "cross_entropy",
        "D",
        F.cross_entropy,
        lambda: (
            _case("default", _MATRIX, _LABELS),
            _case("class-first", _MATRIX.T, np.array([1, 1]), axis=0),
            _case(
                "spatial-class-last",
                np.moveaxis(_SPATIAL_LOGITS, 1, -1),
                _SPATIAL_LABELS,
            ),
            # With two spatial axes, moving the class axis differs from swapping it.
            _case(
                "image-class-last",
                np.linspace(-1.5, 1.7, 24).reshape(2, 2, 3, 2) ** 2,
                np.array([[[0, 1, 0], [1, 1, 0]], [[1, 0, 0], [0, 1, 1]]]),
            ),
            _case("epsilon", _MATRIX, _LABELS, epsilon=0.125),
            _case("extreme", _EXTREME, _LABELS),
        ),
        (0,),
    ),
    OpSpec(
        "binary_cross_entropy",
        "D",
        F.binary_cross_entropy,
        _probability_loss,
        (0, 1),
    ),
    OpSpec(
        "binary_cross_entropy_with_logits",
        "D",
        F.binary_cross_entropy_with_logits,
        _logit_loss,
        (0, 1),
    ),
    OpSpec(
        "dice",
        "D",
        None,
        lambda: (
            _case("default", _PROBS, _TARGET),
            InputCase("smooth", (_PROBS, _TARGET), {"smooth": 0.25}),
        ),
        (0, 1),
    ),
    OpSpec("binary_cross_entropy_dice", "D", None, _example(_MATRIX, _TARGET), (0, 1)),
    OpSpec(
        "cosine_similarity",
        "D",
        F.cosine_similarity,
        lambda: (
            _case("default", _MATRIX, _TARGET),
            _case("broadcast", _MATRIX, _TARGET[:1]),
            _case("epsilon", _MATRIX * 0.01, _TARGET, epsilon=0.25),
        ),
        (0, 1),
    ),
    OpSpec(
        "focal",
        "D",
        None,
        lambda: (
            _case("default", _MATRIX, _TARGET),
            _case("broadcast-alpha-gamma", _MATRIX, _TARGET[:1], alpha=0.3, gamma=1.5),
            _case("gamma-zero", _MATRIX, _TARGET, gamma=0.0),
            _case("scalar", np.array(-0.4), np.array(1.0)),
        ),
        (0, 1),
    ),
    OpSpec(
        "huber",
        "D",
        F.huber_loss,
        lambda: (
            _case("default", _MATRIX, _TARGET),
            _case("broadcast-delta", _MATRIX, _TARGET[:1], delta=0.6),
            _case(
                "transition",
                np.array([0.5, -0.5]),
                np.zeros(2),
                delta=0.5,
                smooth=False,
            ),
        ),
        (0, 1),
    ),
    OpSpec(
        "kl_divergence",
        "D",
        F.kl_div,
        lambda: (
            _case("default", _PROBS, _PROBS[:, ::-1]),
            _case("broadcast", _PROBS, _PROBS[:1]),
            _case("epsilon", _PROBS, _PROBS[:, ::-1], epsilon=0.25),
        ),
        (0, 1),
    ),
    OpSpec(
        "triplet",
        "D",
        None,
        lambda: (
            _case("default", _MATRIX, _MATRIX[:, ::-1], _MATRIX + 0.2),
            _case(
                "broadcast-margin-epsilon",
                _MATRIX,
                _MATRIX[:1] + 0.2,
                _MATRIX[:, ::-1],
                margin=1.5,
                epsilon=0.05,
            ),
        ),
        (0, 1, 2),
    ),
    OpSpec("bbox_iou", "D", None, _box_pairs, (0, 1)),
    OpSpec("iou_loss", "D", None, _box_pairs, (0, 1)),
    OpSpec(
        "dropout",
        "D",
        None,
        lambda: (
            _case("default", _MATRIX, 0.75),
            _case("evaluation", _MATRIX, 0.3, training=False),
            _case("all-kept", _MATRIX, 1.0),
            _case("statistics", np.ones((128, 64)), 0.3, smooth=False),
        ),
        (0,),
    ),
    OpSpec(
        "multinomial",
        "D",
        None,
        lambda: (
            _case("default", _PROBS),
            _case(
                "categorical",
                np.array([[0.25, 0.75, 0.0], [0.0, 0.0, 1.0]]),
                num_samples=4096,
            ),
            # The same distributions as unnormalized weights.
            _case(
                "weights",
                np.array([[5.0, 15.0, 0.0], [0.0, 0.0, 1.0]]),
                num_samples=4096,
            ),
        ),
    ),
)


OPS = (*_A, *_B, *_C, *_D)
