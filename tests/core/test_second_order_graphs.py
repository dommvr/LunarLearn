"""Higher derivatives of random graphs, at kinks and at zeros."""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

SHAPES = ((3, 3), (1, 3), (3, 1))

# Each entry holds the same (3, 3) -> (3, 3) function for LunarLearn and PyTorch. Scales and
# offsets keep the third derivatives of a chain moderate and the arguments inside the domains.
UNARY = (
    (lambda ops, a: ops.exp(a * 0.3), lambda a: torch.exp(a * 0.3)),
    (lambda ops, a: ops.log(a * a + 1.5), lambda a: torch.log(a * a + 1.5)),
    (lambda ops, a: ops.sqrt(a * a + 0.7) - ops.cos(a), lambda a: torch.sqrt(a * a + 0.7) - torch.cos(a)),
    (lambda ops, a: ops.erf(a) + a ** 3 * 0.1, lambda a: torch.erf(a) + a ** 3 * 0.1),
    (lambda ops, a: ops.transpose(a).reshape(1, 9).reshape(3, 3) * a, lambda a: a.T * a),
    (lambda ops, a: ops.cumsum(a, axis=1).mean(axis=0, keepdims=True) * a,
     lambda a: a.cumsum(1).mean(0, keepdim=True) * a),
    (lambda ops, a: ops.max(a, axis=0, keepdims=True) * a, lambda a: a.amax(0, keepdim=True) * a),
    (lambda ops, a: a / ops.norm(a, axis=1, keepdims=True, eps=0),
     lambda a: a / torch.linalg.vector_norm(a, dim=1, keepdim=True)),
    (lambda ops, a: ops.normalize(a, axis=-1, epsilon=0.2),
     lambda a: a / (torch.linalg.vector_norm(a, dim=-1, keepdim=True) + 0.2)),
    (lambda ops, a: ops.sort(a, dim=1)[0] * a[1:2], lambda a: a.sort(1)[0] * a[1:2]),
)
BINARY = (
    (lambda ops, a, b: a - b * a, lambda a, b: a - b * a),
    (lambda ops, a, b: a / (b * b + 1.3), lambda a, b: a / (b * b + 1.3)),
    (lambda ops, a, b: (a * a + 0.8) ** (b * 0.2), lambda a, b: (a * a + 0.8) ** (b * 0.2)),
    (lambda ops, a, b: (a @ b) * 0.4, lambda a, b: (a @ b) * 0.4),
    (lambda ops, a, b: (a @ b[0]).reshape(3, 1) * b * 0.4, lambda a, b: (a @ b[0]).reshape(3, 1) * b * 0.4),
    (lambda ops, a, b: ops.maximum(a, b) * a, lambda a, b: torch.maximum(a, b) * a),
    (lambda ops, a, b: ops.concatenate([a, b, a], axis=0)[2:5] * b, lambda a, b: torch.cat([a, b, a])[2:5] * b),
)


def _random_graph(rng):
    """Draw a chain of operations. Most of them use one of the last three results."""
    steps = []
    for count in range(3, 3 + int(rng.integers(4, 8))):
        family = UNARY if rng.random() < 0.5 else BINARY
        steps.append((family[rng.integers(len(family))], int(rng.integers(count - 3, count)), int(rng.integers(count))))
    return steps


def _evaluate(steps, inputs, ops=None):
    values = [x * (ops.ones((3, 3)) if ops else torch.ones(3, 3, dtype=x.dtype)) for x in inputs]
    for functions, i, j in steps:
        operands = (values[i],) if functions in UNARY else (values[i], values[j])
        values.append(functions[0](ops, *operands) if ops else functions[1](*operands))
    # The sum over all results keeps every step on the path. The third derivative
    # of a cube is constant, so all three orders still depend on every input.
    return sum((v * v * v).mean() for v in values)


@pytest.mark.parametrize("seed", range(10))
def test_random_graph_up_to_third_order(lunar, ops_backend, seed):
    rng = np.random.default_rng(seed)
    steps = _random_graph(rng)
    xs = tuple(lunar.Tensor(rng.standard_normal(shape), requires_grad=True) for shape in SHAPES)
    txs = tuple(to_torch(x, requires_grad=True) for x in xs)
    y, ty = _evaluate(steps, xs, lunar.ops), _evaluate(steps, txs)
    for _ in range(3):
        grads = lunar.autograd.grad(y, xs, create_graph=True)
        refs = torch.autograd.grad(ty, txs, create_graph=True)
        for actual, ref in zip(grads, refs, strict=True):
            assert_close_torch(actual, ref.detach())
        # Project on a new direction, so that the next order is a product with it.
        directions = [rng.standard_normal(shape) for shape in SHAPES]
        y = sum((g * lunar.Tensor(d)).sum() for g, d in zip(grads, directions, strict=True))
        ty = sum((g * torch.from_numpy(d)).sum() for g, d in zip(refs, directions, strict=True))


@pytest.mark.parametrize("ours,theirs,values", [
    pytest.param(lambda ops, x: ops.abs(x) * x, lambda x: x.abs() * x, [0., -1., 2.], id="abs"),
    pytest.param(lambda ops, x: ops.clip(x, -1., 1.) ** 2, lambda x: x.clip(-1., 1.) ** 2,
                 [-1., 1., 0.5, 2.], id="clip"),
    pytest.param(lambda ops, x: ops.max(x) ** 2, lambda x: x.amax() ** 2, [1., 1., 0.], id="max"),
    pytest.param(lambda ops, x: ops.maximum(x, ops.flip(x, axis=0)) ** 2, lambda x: torch.maximum(x, x.flip(0)) ** 2,
                 [2., 1., 3.], id="maximum-same-value"),
    pytest.param(lambda ops, x: ops.maximum(x, 1.) ** 2,
                 lambda x: torch.maximum(x, torch.ones_like(x)) ** 2, [1., 2., 0.], id="maximum"),
    pytest.param(lambda ops, x: ops.minimum(x, 1.) ** 2,
                 lambda x: torch.minimum(x, torch.ones_like(x)) ** 2, [1., 2., 0.], id="minimum"),
])
def test_kinks(lunar, ops_backend, ours, theirs, values):
    x = lunar.Tensor(values, requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    dx, = lunar.autograd.grad(ours(lunar.ops, x).sum(), x, create_graph=True)
    ref, = torch.autograd.grad(theirs(tx).sum(), tx, create_graph=True)
    assert_close_torch(dx, ref.detach())
    assert_close_torch(lunar.autograd.grad(dx.sum(), x)[0], torch.autograd.grad(ref.sum(), tx)[0])


def test_power_of_zero(lunar, ops_backend):
    # f = a^b at a = 0. PyTorch returns nan for the derivatives along b, so use the limits:
    # df/db = a^b ln(a) -> 0 and d(df/db)/da = a^(b-1) (1 + b ln(a)) -> 0 for b = 2,
    # d2f/db2 = a^b ln(a)^2 -> 0. The exponent 0 gives a constant in a.
    a = lunar.Tensor([0., 0.], requires_grad=True)
    b = lunar.Tensor([2., 0.], requires_grad=True)
    da, db = lunar.autograd.grad((a ** b).sum(), (a, b), create_graph=True)
    assert_close_torch(da, [0., 0.])
    assert_close_torch(db, [0., 0.])
    daa, = lunar.autograd.grad(da.sum(), a, retain_graph=True)
    assert_close_torch(daa, [2., 0.])
    dba, dbb = lunar.autograd.grad(db[0:1].sum(), (a, b))
    assert_close_torch(dba, [0., 0.])
    assert_close_torch(dbb, [0., 0.])


def test_zero_rows_have_finite_first_gradient(lunar, ops_backend):
    x = lunar.Tensor([[0., 0.], [3., 4.]], requires_grad=True)
    norm, = lunar.autograd.grad(lunar.ops.norm(x, axis=1, eps=0).sum(), x, create_graph=True)
    assert_close_torch(norm, [[0., 0.], [0.6, 0.8]])
    # x / (r + eps): the zero row has the derivative 1 / eps. In the other row r = 5, so
    # g/(r+eps) - x (x.g) / (r (r+eps)^2) = 1/5.5 - x 7 / (5 * 5.5^2).
    unit, = lunar.autograd.grad(lunar.ops.normalize(x, axis=1, epsilon=0.5).sum(), x, create_graph=True)
    slope = 7 / (5 * 5.5 ** 2)
    assert_close_torch(unit, [[2., 2.], [1 / 5.5 - 3 * slope, 1 / 5.5 - 4 * slope]])


def test_rule_behind_the_input_is_not_needed(lunar, ops_backend):
    z = lunar.Tensor([3.], requires_grad=True)
    h = lunar.ops.unary_op(z, lambda t: t * t, lambda g, t: 2 * t * g, "square")
    dh, = lunar.autograd.grad(h ** 3, h, create_graph=True)
    assert_close_torch(dh, [243.])
    assert_close_torch(lunar.autograd.grad(dh, h)[0], [54.])


def test_array_from_hook_is_rejected(lunar, ops_backend):
    x = lunar.Tensor([2.], requires_grad=True)
    x.register_grad_hook(lambda g: ops_backend.xp.ones(1))
    y = x * x
    assert_close_torch(lunar.autograd.grad(y, x, retain_graph=True)[0], [1.])
    with pytest.raises(TypeError, match="Tensor or None"):
        lunar.autograd.grad(y, x, create_graph=True)
