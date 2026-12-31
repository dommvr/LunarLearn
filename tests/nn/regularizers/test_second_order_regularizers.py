"""Jacobian, HessianTrace and Contractive against torch.autograd.functional.

Each penalty contains a derivative, so its gradient with respect to the weights
needs second-order (Jacobian, Contractive) or third-order (HessianTrace) rules.
The references build the full Jacobian, Hessian-vector product or Hessian in
PyTorch with create_graph=True and differentiate the result once more.

No test changes requires_grad or frozen while a derivative with a graph through
checkpoint is alive (K-1027, D-284). Flags are set before the forward pass.
"""

import gc
import weakref

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.autograd import functional

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn import Module, Sequential
from lunarlearn.nn import regularizers as reg
from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.layers import RNN, CheckpointBlock, Conv2D, Dense, Dropout, Embedding
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch

_LR = 0.125
_BATCH = 3
_STEPS = 3
_SEED = 1234
# Float16 compute on the GPU against a float64 loop, as in test_activity_regularizers.
_AMP = dict(rtol=1e-3, atol=2e-4)


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    # A rejected step must not leak scaler state into another test.
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request, lunar):
    """Run on the CPU in float64 or on the GPU in float32."""
    if request.param == "gpu":
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    return request.param


# =====================================================================
# Networks and PyTorch references
# =====================================================================

class _Net(Module):
    """A tanh layer and a Dense head that keep the pair used by Jacobian.

    kind "mlp": Dense(4) on inputs (N, 2). kind "conv": Conv2D(2, 2) on (N, 1, 3, 3).
    `layer`, `head` and `twin` repeat the computation in PyTorch.
    """

    def __init__(self, kind="mlp", *, wrap=lambda layer: layer):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            hidden, self.features, width = Dense(4, activation="tanh"), (2,), 4
        else:
            hidden, self.features, width = Conv2D(2, 2, activation="tanh"), (1, 3, 3), 8
        hidden.initialize(self.features)
        self.hidden = wrap(hidden)
        self.out = Dense(3)
        self.out.initialize((width,))
        rng = np.random.default_rng(42)
        for p in self.weights:
            p.data[...] = backend.xp.asarray(rng.normal(scale=0.5, size=p.shape))

    @property
    def weights(self):
        """The hidden weight and bias, then the weight and bias of the head."""
        return self.parameters()

    def forward(self, x):
        h = self.hidden(x)
        out = self.out(h.reshape(h.shape[0], -1))
        self.last_input, self.last_output = x, out
        return out

    def torch_weights(self):
        return tuple(to_torch(p.data, requires_grad=True) for p in self.weights)

    def layer(self, weights, x):
        w, b = weights[0], weights[1].flatten()
        # LunarLearn stores Conv2D kernels as (groups, out/groups, in/groups, kh, kw).
        return torch.tanh(F.linear(x, w, b) if self.kind == "mlp" else F.conv2d(x, w.flatten(0, 1), b))

    @staticmethod
    def head(weights, h):
        return F.linear(h.flatten(1), weights[2], weights[3].flatten())

    def twin(self, weights, x):
        return self.head(weights, self.layer(weights, x))

    def data(self, batches=1, seed=7):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(batches * _BATCH, *self.features))
        return x, rng.integers(3, size=len(x), dtype=np.int64)


def _input(x, tracked=True):
    return Tensor(backend.xp.asarray(x), dtype=backend.DTYPE, requires_grad=tracked)


def _labels(y):
    return Tensor(backend.xp.asarray(y), dtype="int64")


def _reference_input(x):
    return torch.tensor(x, dtype=torch.float64 if backend.DTYPE == np.float64 else torch.float32)


def _jacobian_blocks(func, x):
    """Return dy_n/dx_n with shape (N, D, P) from the full Jacobian of a batch."""
    full = functional.jacobian(func, x, create_graph=True)
    n = len(x)
    samples = torch.arange(n)
    return full.reshape(n, -1, n, x[0].numel())[samples, :, samples]


def _jacobian_norm(func, x):
    """Mean over samples of the squared Frobenius norm of dy_n/dx_n."""
    return _jacobian_blocks(func, x).square().sum() / len(x)


def _draw_probes(shapes, count):
    """Repeat the Rademacher draws of HessianTrace: per probe, one array per weight."""
    xp = backend.xp
    signs = xp.array([-1.0, 1.0])
    return [[to_torch(xp.random.choice(signs, size=shape)) for shape in shapes] for _ in range(count)]


def _hutchinson(loss, weights, probes):
    """Mean of v·(H v) with Hessian-vector products from PyTorch."""
    total = 0.0
    for probe in probes:
        v = tuple(a.to(w.dtype) for a, w in zip(probe, weights, strict=True))
        _, products = functional.hvp(loss, weights, v, create_graph=True)
        total = total + sum((a * b).sum() for a, b in zip(v, products, strict=True))
    return total / len(probes)


def _check(penalty, expected, params, refs, **tol):
    """Compare a penalty and its gradient. A missing gradient equals zero."""
    assert_close_torch(penalty, expected, **tol)
    actual = autograd.grad(penalty, params, allow_unused=True)
    grads = torch.autograd.grad(expected, refs, allow_unused=True)
    assert any(g is not None and g.abs().max() > 1e-3 for g in grads)
    for g, ref, p in zip(actual, grads, refs, strict=True):
        ref = torch.zeros_like(p) if ref is None else ref
        assert_close_torch(np.zeros(p.shape, ref.numpy().dtype) if g is None else g, ref, **tol)


# =====================================================================
# 1. Jacobian
# =====================================================================

@pytest.mark.parametrize("kind", ["mlp", "conv"])
def test_jacobian_matches_torch(device, kind):
    net = _Net(kind)
    x, _ = net.data()
    net(_input(x))
    weights = net.torch_weights()
    expected = 0.3 * _jacobian_norm(lambda t: net.twin(weights, t), _reference_input(x))
    _check(reg.Jacobian(lam=0.3)(net), expected, net.weights, weights)


def test_jacobian_of_output_with_spatial_axes(device):
    # The output (N, 2, 2, 2) has eight elements per sample.
    net = _Net("conv")
    x, _ = net.data()
    x_ll = _input(x)
    net.last_input, net.last_output = x_ll, net.hidden(x_ll)
    weights = net.torch_weights()[:2]
    expected = 0.3 * _jacobian_norm(lambda t: net.layer(weights, t), _reference_input(x))
    _check(reg.Jacobian(lam=0.3)(net), expected, net.weights[:2], weights)


def test_jacobian_samples_output_elements(device):
    net = _Net()
    x, _ = net.data()
    net(_input(x))
    weights = net.torch_weights()
    blocks = _jacobian_blocks(lambda t: net.twin(weights, t), _reference_input(x))
    backend.xp.random.seed(_SEED)
    chosen = backend.to_device(backend.xp.random.choice(3, 2, replace=False), "cpu").tolist()
    backend.xp.random.seed(_SEED)
    penalty = reg.Jacobian(lam=0.3, num_samples=2)(net)
    # Each of the 3 outputs is chosen with probability 2/3, so the factor 3/2 makes
    # the estimate unbiased.
    expected = 0.3 * 3 / 2 * blocks[:, chosen].square().sum() / len(x)
    _check(penalty, expected, net.weights, weights)


def test_jacobian_uses_all_outputs_if_samples_suffice(lunar):
    net = _Net()
    net(_input(net.data()[0]))
    exact = reg.Jacobian(lam=0.3)(net)
    assert_close_torch(reg.Jacobian(lam=0.3, num_samples=3)(net), exact)
    assert_close_torch(reg.Jacobian(lam=0.3, num_samples=7)(net), exact)


@pytest.mark.parametrize("num_samples", [0, -1, 1.5])
def test_jacobian_rejects_invalid_num_samples(num_samples):
    with pytest.raises(ValueError, match="num_samples"):
        reg.Jacobian(num_samples=num_samples)


@pytest.mark.parametrize("case", ["missing", "untracked", "no_grad"])
def test_jacobian_without_usable_pair_is_an_error(lunar, case):
    # A zero penalty would hide that the model is trained without it.
    net = _Net()
    x = _input(net.data()[0], tracked=case != "untracked")
    if case == "no_grad":
        with backend.no_grad():
            net(x)
    elif case == "untracked":
        net(x)
    with pytest.raises(ValueError, match="last_input.*last_output|requires_grad"):
        reg.Jacobian()(net)


# =====================================================================
# 2. HessianTrace
# =====================================================================

def _hessian_case(kind="mlp"):
    net = _Net(kind)
    x, y = net.data()
    weights = net.torch_weights()
    tx, ty = _reference_input(x), torch.from_numpy(y)
    return net, _input(x, tracked=False), _labels(y), weights, lambda *w: F.cross_entropy(net.twin(w, tx), ty)


@pytest.mark.parametrize("kind,probes", [("mlp", 1), ("mlp", 3), ("conv", 2)])
def test_hessian_trace_matches_hvp(device, kind, probes):
    net, x, y, weights, loss = _hessian_case(kind)
    backend.xp.random.seed(_SEED)
    draws = _draw_probes([p.shape for p in net.weights], probes)
    backend.xp.random.seed(_SEED)
    penalty = reg.HessianTrace(lam=0.3, probes=probes)(net, CrossEntropy(eps=0), x, y)
    _check(penalty, 0.3 * _hutchinson(loss, weights, draws), net.weights, weights)


def test_hessian_trace_estimates_exact_trace(lunar):
    net, x, y, weights, loss = _hessian_case()
    blocks = functional.hessian(loss, weights)
    sizes = [w.numel() for w in weights]
    H = torch.cat([torch.cat([b.reshape(m, n) for b, n in zip(row, sizes, strict=True)], 1)
                   for row, m in zip(blocks, sizes, strict=True)])
    # For v with independent ±1 entries Var(v·Hv) = 2 * (sum of squared off-diagonal entries).
    probes = 256
    sigma = (2 * (H.square().sum() - H.diagonal().square().sum()) / probes).sqrt().item()
    trace = H.diagonal().sum().item()
    assert trace > 8 * sigma  # The tolerance of 4 sigma rejects a wrong scale.
    np.random.seed(_SEED)
    estimate = reg.HessianTrace(lam=1.0, probes=probes)(net, CrossEntropy(eps=0), x, y)
    assert abs(estimate.item() - trace) < 4 * sigma


class _Weights(Module):
    """Two weights without layers, for losses with a known Hessian."""

    def __init__(self):
        super().__init__()
        from lunarlearn.core.tensor import Parameter

        self.a = Parameter(np.array([1.0, -2.0]))
        self.b = Parameter(np.array([[0.5], [3.0]]))

    def forward(self, x):
        return self.a.to_compute(), self.b.to_compute()


def test_hessian_trace_of_diagonal_hessian_is_exact(device):
    # L = sum a**4 + sum b**2: H is diagonal, so v·Hv = tr H = 12 * sum a**2 + 2 * 2.
    model = _Weights()
    penalty = reg.HessianTrace(lam=0.5)(model, lambda out, y: ops.sum(out[0] ** 4) + ops.sum(out[1] ** 2), 0, 0)
    assert_close_torch(penalty, np.array(0.5 * (12 * 5 + 4), dtype=backend.DTYPE))
    grad_a, = autograd.grad(penalty, model.a)
    assert_close_torch(grad_a, np.array([12.0, -24.0], dtype=backend.DTYPE))


def test_hessian_trace_of_linear_loss_is_zero(lunar):
    model = _Weights()
    penalty = reg.HessianTrace(lam=0.5)(model, lambda out, y: ops.sum(out[0]) + ops.sum(3 * out[1]), 0, 0)
    assert penalty.item() == 0


@pytest.mark.parametrize("with_layer", [True, False])
def test_hessian_trace_leaves_model_unchanged(lunar, with_layer):
    net, x, y, _, _ = _hessian_case()
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    net(x)
    before = [p.data.copy() for p in net.weights]
    reg.HessianTrace(probes=2, with_layer=with_layer)(net, CrossEntropy(eps=0), x, y).backward()
    for p, value in zip(net.weights, before, strict=True):
        np.testing.assert_array_equal(p.data, value)
    # The extra forward pass must not add a second activity penalty of the same batch.
    assert len(net.pop_activity_penalties()) == 1


@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_hessian_trace_skips_frozen_weights(lunar, owner):
    net, x, y, weights, _ = _hessian_case()
    (net.hidden.W if owner == "parameter" else net.hidden).frozen = True
    trained = [i for i in range(4) if i > (0 if owner == "parameter" else 1)]
    tx, ty = _reference_input(net.data()[0]), torch.from_numpy(net.data()[1])

    def loss(*chosen):
        w = [w.detach() for w in weights]
        for i, value in zip(trained, chosen, strict=True):
            w[i] = value
        return F.cross_entropy(net.twin(w, tx), ty)

    np.random.seed(_SEED)
    draws = _draw_probes([net.weights[i].shape for i in trained], 2)
    np.random.seed(_SEED)
    penalty = reg.HessianTrace(lam=0.3, probes=2)(net, CrossEntropy(eps=0), x, y)
    refs = tuple(weights[i] for i in trained)
    _check(penalty, 0.3 * _hutchinson(loss, refs, draws), [net.weights[i] for i in trained], refs)


def test_hessian_trace_skips_frozen_master(lunar):
    # Layers use a detached copy of a frozen weight, but a direct use of the master keeps its graph.
    model = _Weights()
    model.a.frozen = True
    penalty = reg.HessianTrace(lam=0.5)(
        model, lambda out, y: ops.sum(model.a.master ** 4) + ops.sum(out[1] ** 2), 0, 0)
    assert penalty.item() == pytest.approx(0.5 * 4)


def test_hessian_trace_requires_batch(lunar):
    net = _Net()
    with pytest.raises(ValueError, match="loss_fn, X, y"):
        reg.HessianTrace()(net)


@pytest.mark.parametrize("probes", [0, -1, 1.5])
def test_hessian_trace_rejects_invalid_probes(probes):
    with pytest.raises(ValueError, match="probes"):
        reg.HessianTrace(probes=probes)


def test_hessian_trace_state():
    state = reg.HessianTrace(lam=0.3, probes=4).state_dict()
    restored = reg.HessianTrace()
    restored.load_state_dict(state)
    assert (restored.lam, restored.probes, restored.combine_mode) == (0.3, 4, "override")


# =====================================================================
# 3. Roles: neither penalty is a sum over single weights
# =====================================================================

@pytest.mark.parametrize("role", ["loss", "composite", "layer"])
@pytest.mark.parametrize("cls", [reg.Jacobian, reg.HessianTrace])
def test_model_penalties_are_not_weight_penalties(lunar, cls, role):
    # These roles call loss(param). A zero there would drop the penalty without a trace.
    net = _Net()
    net(_input(net.data()[0]))
    penalty = reg.L2(0.1)
    if role == "composite":
        penalty = penalty + cls()
    elif role == "layer":
        net.hidden.regularizer = cls()
    with pytest.raises(TypeError, match=cls.__name__):
        cls().loss(net.weights[0]) if role == "loss" else penalty(net)


# =====================================================================
# 4. Contractive
# =====================================================================

@pytest.mark.parametrize("tracked", [True, False], ids=["tracked", "raw"])
@pytest.mark.parametrize("kind", ["mlp", "conv"])
def test_contractive_matches_torch(device, kind, tracked):
    net = _Net(kind)
    net.hidden.activity_regularizer = reg.Contractive(lam=0.3)
    x, _ = net.data()
    x_ll = _input(x, tracked)
    net(x_ll)
    penalty, = net.pop_activity_penalties()
    weights = net.torch_weights()
    expected = 0.3 * _jacobian_norm(lambda t: net.layer(weights, t), _reference_input(x))
    _check(penalty, expected, net.weights[:2], weights[:2])
    assert x_ll.requires_grad is tracked and x_ll.grad is None


def test_contractive_reaches_earlier_layers(device):
    # J of the second layer depends on its input h, hence on the weights that made h.
    first, second = Dense(4, activation="tanh"), Dense(3, activation="sigmoid")
    first.initialize((2,))
    second.initialize((4,))
    second.activity_regularizer = reg.Contractive(lam=0.3)
    x = np.random.default_rng(7).normal(size=(3, 2))
    model = Sequential(first, second)
    model(_input(x, tracked=False))
    penalty, = model.pop_activity_penalties()
    params = [first.W, first.b, second.W, second.b]
    w1, b1, w2, b2 = refs = [to_torch(p.data, requires_grad=True) for p in params]
    h = torch.tanh(F.linear(_reference_input(x), w1, b1.flatten()))
    expected = 0.3 * _jacobian_norm(lambda t: torch.sigmoid(F.linear(t, w2, b2.flatten())), h)
    _check(penalty, expected, params, refs)


def test_contractive_sigmoid_formula(lunar):
    # Rifai et al. (2011), eq. for a sigmoid encoder: sum_j (h_j (1 - h_j))² * sum_i W_ji².
    layer = Dense(3, activation="sigmoid")
    layer.initialize((2,))
    layer.activity_regularizer = reg.Contractive(lam=0.3)
    x = np.random.default_rng(7).normal(size=(4, 2))
    h = layer(_input(x, tracked=False)).data
    penalty, = layer.pop_activity_penalties()
    per_sample = ((h * (1 - h)) ** 2 * (layer.W.data ** 2).sum(axis=1)).sum(axis=1)
    assert_close_torch(penalty, np.array(0.3 * per_sample.mean()))


@pytest.mark.parametrize("tracked", [True, False], ids=["tracked", "raw"])
@pytest.mark.parametrize("how", ["positional", "keyword"])
def test_contractive_on_layer_with_extra_arguments(device, how, tracked):
    rng = np.random.default_rng(5)
    x, h0 = rng.normal(size=(2, 3, 2)), rng.normal(size=(2, 2))
    layer = RNN(2, bias=False)
    layer.initialize((3, 2))
    params = [layer.cell.Wxh, layer.cell.Whh]
    layer.activity_regularizer = reg.Contractive(lam=0.3)
    state = _input(h0, tracked=False)
    if how == "positional":
        layer(_input(x, tracked), state)
    else:
        layer(_input(x, tracked), initial_state=state)
    penalty, = layer.pop_activity_penalties()

    wxh, whh = refs = [to_torch(p.data, requires_grad=True) for p in params]
    t_h0 = _reference_input(h0)

    def last_state(t):
        h = t_h0
        for step in range(3):
            h = torch.tanh(t[:, step] @ wxh + h @ whh)
        return h

    _check(penalty, 0.3 * _jacobian_norm(last_state, _reference_input(x)), params, refs)


@pytest.mark.parametrize("tracked", [True, False], ids=["tracked", "raw"])
def test_contractive_rejects_tuple_output(lunar, tracked):
    layer = RNN(2)
    layer.activity_regularizer = reg.Contractive()
    with pytest.raises(TypeError, match="RNN.*tuple"):
        layer(_input(np.ones((2, 3, 2)), tracked), return_state=True)
    assert layer.pop_activity_penalties() == []


def test_contractive_rejects_integer_input(lunar):
    layer = Embedding(5, 3)
    layer.activity_regularizer = reg.Contractive()
    with pytest.raises(TypeError, match="Embedding.*int64"):
        layer(_labels([[0, 1], [2, 3]]))


def test_contractive_counts_child_penalties_once(lunar):
    net = _Net()
    block = ModuleList([net.hidden, net.out])
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    block.activity_regularizer = reg.Contractive(lam=0.3)
    x, _ = net.data()
    block(_input(x, tracked=False))
    child, contractive = net.hidden.pop_activity_penalties() + block.pop_activity_penalties()
    weights = net.torch_weights()
    assert_close_torch(child, 0.5 * net.layer(weights, _reference_input(x)).square().mean())
    # On a whole model Contractive is the Jacobian penalty.
    _check(contractive, 0.3 * _jacobian_norm(lambda t: net.twin(weights, t), _reference_input(x)),
           net.weights, weights)
    # Collection resumes after the second pass.
    block(_input(x, tracked=False))
    assert len(block.pop_activity_penalties()) == 2


def test_contractive_uses_mask_of_tracked_forward(lunar):
    # A tracked input needs no second forward, so the Jacobian has the mask of the output.
    layer = Dropout(0.5)
    layer.activity_regularizer = reg.Contractive(lam=1.0)
    out = layer(_input(np.ones((2, 6))))
    penalty, = layer.pop_activity_penalties()
    # For x = 1 the output equals the mask, the diagonal of the Jacobian.
    assert 0 < np.count_nonzero(out.data) < 12
    assert_close_torch(penalty, np.array((out.data ** 2).sum() / 2))


def test_contractive_without_training_or_gradients(lunar):
    net = _Net()
    net.hidden.activity_regularizer = reg.Contractive()
    x = _input(net.data()[0])
    with backend.no_grad():
        net(x)
    net.eval()
    net(x)
    assert net.pop_activity_penalties() == []


@pytest.mark.parametrize("name", ["contractive", "jacobian"])
def test_final_backward_releases_both_graphs(lunar, name):
    net = _Net()
    if name == "contractive":
        net.hidden.activity_regularizer = reg.Contractive()
    enabled = gc.isenabled()
    gc.disable()
    try:
        out = net(_input(net.data()[0]))
        node = weakref.ref(out._prev[0])
        penalty = net.pop_activity_penalties()[0] if name == "contractive" else reg.Jacobian()(net)
        (ops.mean(out ** 2) + penalty).backward()
        del penalty
        assert node() is None
    finally:
        if enabled:
            gc.enable()


# =====================================================================
# 5. checkpoint: penalties around a segment, flags unchanged (K-1027, D-284)
# =====================================================================

@pytest.mark.parametrize("name", ["jacobian", "hessian", "contractive", "contractive_raw"])
def test_penalty_over_checkpoint_matches_plain_block(device, name):
    results = []
    for wrap in (lambda layer: layer, CheckpointBlock):
        net = _Net("conv", wrap=wrap)
        x, y = net.data()
        if name.startswith("contractive"):
            net.hidden.activity_regularizer = reg.Contractive(lam=0.3)
        x_ll = _input(x, tracked=name in ("jacobian", "contractive"))
        if name == "hessian":
            backend.xp.random.seed(_SEED)
            penalty = reg.HessianTrace(lam=0.3, probes=2)(net, CrossEntropy(eps=0), x_ll, _labels(y))
        else:
            net(x_ll)
            penalty = reg.Jacobian(lam=0.3)(net) if name == "jacobian" else net.pop_activity_penalties()[0]
        grads = autograd.grad(penalty, net.weights, allow_unused=True)
        results.append((penalty, grads))
    (plain, expected), (penalty, grads) = results
    assert_close_torch(penalty, plain)
    assert expected[0] is not None
    for g, ref in zip(grads, expected, strict=True):
        assert (g is None) == (ref is None)
        if g is not None:
            assert_close_torch(g, ref)


@pytest.mark.parametrize("tracked", [True, False], ids=["tracked", "raw"])
def test_contractive_inside_checkpoint_is_an_error(lunar, tracked):
    # A segment cannot hold a gradient with a graph (K-1026). The penalty belongs on the block.
    net = _Net(wrap=CheckpointBlock)
    net.hidden.block.activity_regularizer = reg.Contractive()
    with pytest.raises(RuntimeError, match="outside checkpoint"):
        net(_input(net.data()[0], tracked))
    assert net.pop_activity_penalties() == []


# =====================================================================
# 6. Trainer, also with AMP
# =====================================================================

_PENALTIES = ["contractive", "contractive_head", "jacobian", "hessian"]


def _attach(name, net, trainer, loss_fn, lam):
    """Set up one penalty with the public Trainer hooks from the docstrings."""
    if name == "contractive":
        net.hidden.activity_regularizer = reg.Contractive(lam)
    elif name == "contractive_head":
        net.out.activity_regularizer = reg.Contractive(lam)
    elif name == "jacobian":
        trainer.register_hook("on_batch_start", lambda trainer, X, **logs: X.requires_grad_())
        trainer.regularization(reg.Jacobian(lam))
    else:
        penalty, batch = reg.HessianTrace(lam, probes=2), {}
        trainer.register_hook("on_batch_start", lambda trainer, X, y, **logs: batch.update(X=X, y=y))
        trainer.regularization(lambda model: penalty(model, loss_fn, **batch))


def _reference_penalty(name, net, weights, x, y, probes):
    if name == "contractive":
        return _jacobian_norm(lambda t: net.layer(weights, t), x)
    if name == "contractive_head":
        return _jacobian_norm(lambda h: net.head(weights, h), net.layer(weights, x))
    if name == "jacobian":
        return _jacobian_norm(lambda t: net.twin(weights, t), x)
    return _hutchinson(lambda *w: F.cross_entropy(net.twin(w, x), y), weights, probes)


def _train_both(name, kind, lam, **tol):
    net = _Net(kind)
    x, y = net.data(_STEPS)
    weights = tuple(w.detach().double().requires_grad_() for w in net.torch_weights())
    backend.xp.random.seed(_SEED)
    probes = [_draw_probes([p.shape for p in net.weights], 2) for _ in range(_STEPS)] if name == "hessian" else None
    optimizer = torch.optim.SGD(weights, lr=_LR)
    changes = []
    for step, (tx, ty) in enumerate(zip(torch.from_numpy(x).split(_BATCH), torch.from_numpy(y).split(_BATCH),
                                        strict=True)):
        optimizer.zero_grad()
        penalty = lam * _reference_penalty(name, net, weights, tx, ty, probes and probes[step])
        changes.append(torch.autograd.grad(penalty, weights, retain_graph=True, allow_unused=True)[2 * (
            name == "contractive_head")].abs().max())
        (F.cross_entropy(net.twin(weights, tx), ty) + penalty).backward()
        optimizer.step()
    # The penalty must move the weights by more than the tolerance.
    assert min(changes) > 1e-2

    loss_fn = CrossEntropy(eps=0)
    trainer = Trainer(net, SGD(learning_rate=_LR), loss_fn)
    _attach(name, net, trainer, loss_fn, lam)
    backend.xp.random.seed(_SEED)
    data = ArrayDataset(x.astype(backend.DTYPE), y)
    trainer.train(DataLoader(data, batch_size=_BATCH, shuffle=False))
    assert trainer.trained_steps == _STEPS
    for p, ref in zip(net.weights, weights, strict=True):
        assert_close_torch(p.data, ref, **tol)
    assert net.pop_activity_penalties() == []


@pytest.mark.parametrize("kind", ["mlp", "conv"])
@pytest.mark.parametrize("name", _PENALTIES)
def test_trainer_matches_torch(lunar, name, kind):
    _train_both(name, kind, 0.3, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [16, 2 ** 15])
@pytest.mark.parametrize("name", _PENALTIES)
def test_trainer_with_amp_matches_torch(lunar, gpu, name, scale):
    # trained_steps in _train_both also proves that no step overflowed at the larger scale.
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(scale)
    _train_both(name, "mlp", 0.3, **_AMP)
    assert amp.STATE.scaler.scale == scale


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["contractive", "contractive_raw", "jacobian"])
def test_large_half_precision_jacobian(lunar, gpu, name):
    # J = 300 fits in float16, but J² = 90000 does not (maximum 65504).
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    layer = Dense(1, bias=False)
    layer.initialize((1,))
    layer.W.data[...] = 300.0
    x = Tensor(gpu.ones((2, 1)), dtype="float16", requires_grad=name != "contractive_raw")
    if name != "jacobian":
        layer.activity_regularizer = reg.Contractive(lam=1e-4)
    model = _Weights()
    with amp.autocast():
        out = layer(x)
        assert out.dtype == np.float16
        model.last_input, model.last_output = x, out
        penalty = reg.Jacobian(lam=1e-4)(model) if name == "jacobian" else layer.pop_activity_penalties()[0]
    assert penalty.dtype == np.float32
    np.testing.assert_allclose(penalty.item(), 9.0, rtol=1e-6)


# =====================================================================
# 7. Batch penalties supplied by Trainer without hooks
# =====================================================================

class _BatchNet(_Net):
    """Use the same weights and torch twin without keeping any batch tensors."""

    def forward(self, x, return_activations=False, activations_mode=None):
        h = self.hidden(x)
        scores = self.out(h.reshape(h.shape[0], -1))
        if return_activations:
            assert activations_mode == "dict"
            return scores, {"scores": scores}
        return scores


def _check_batch_training(name, kind, accumulation, *, combined=False, **tol):
    from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision

    net = _BatchNet(kind, wrap=CheckpointBlock if combined else lambda layer: layer)
    weights = tuple(w.detach().double().requires_grad_() for w in net.torch_weights())
    optimizer = torch.optim.SGD(weights, lr=_LR)
    # Include a short final group. The samples and targets change at every step.
    count = 2 * accumulation + 1
    x, y = net.data(count)
    loss_fn = CrossEntropy(eps=0)
    trainer = Trainer(net, SGD(learning_rate=_LR), loss_fn)
    trainer.gradient_options["accumulation_steps"] = accumulation
    penalty = reg.Jacobian(0.2) if name == "jacobian" else reg.HessianTrace(0.2, probes=2)
    if combined:
        penalty = reg.L2(0.1) + penalty
        net.hidden.activity_regularizer = reg.Activity(0.15, mode="l2")
        trainer.deep_supervision = DeepSupervision()
        trainer.deep_supervision.add(AuxiliaryClassifier("scores", lambda z: z, loss_fn, 0.25))
    trainer.regularization(penalty)

    backend.xp.random.seed(_SEED)
    batches = []
    for i in range(count):
        sl = slice(i * _BATCH, (i + 1) * _BATCH)
        batches.append((_input(x[sl], tracked=False), _labels(y[sl])))
        tx, ty = torch.from_numpy(x[sl]), torch.from_numpy(y[sl])
        probes = _draw_probes([w.shape for w in weights], 2) if name == "hessian" else None
        main = F.cross_entropy(net.twin(weights, tx), ty)
        term = _reference_penalty(name, net, weights, tx, ty, probes)
        loss = main + 0.2 * term
        if combined:
            loss = loss + 0.25 * main + 0.15 * net.layer(weights, tx).square().mean()
            loss = loss + 0.05 * sum(w.square().sum() for w in weights[::2])
        group_size = min(accumulation, count - i // accumulation * accumulation)
        (loss / group_size).backward()
        if (i + 1) % accumulation == 0 or i + 1 == count:
            optimizer.step()
            optimizer.zero_grad()

    backend.xp.random.seed(_SEED)
    trainer.train(batches)
    assert trainer.trained_steps == 3
    for p, expected in zip(net.weights, weights, strict=True):
        assert_close_torch(p.data, expected, **tol)
    assert net.pop_activity_penalties() == []
    assert all(not x.requires_grad and x.grad is None for x, _ in batches)


@pytest.mark.parametrize("kind", ["mlp", "conv"])
@pytest.mark.parametrize("name", ["jacobian", "hessian"])
@pytest.mark.parametrize("combined", [False, True])
def test_batch_regularizer_sgd(lunar, kind, name, combined):
    _check_batch_training(name, kind, 2 if combined else 1, combined=combined, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["mlp", "conv"])
@pytest.mark.parametrize("name", ["jacobian", "hessian"])
def test_batch_regularizer_amp(lunar, gpu, kind, name):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1024)
    _check_batch_training(name, kind, 2, **_AMP)
    assert amp.STATE.scaler.scale == 1024


# =====================================================================
# 8. SharpnessAware: current gradients and the derivative of their norm
# =====================================================================

def _sharpness(loss, weights):
    grads = torch.autograd.grad(loss, weights, create_graph=True)
    return 0.2 * sum(g.square().sum() for g in grads)


@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("with_layer", [False, True])
def test_sharpness_batch_gradient(device, detach, with_layer):
    net = _BatchNet()
    x, y = net.data()
    weights = net.torch_weights()
    main = F.cross_entropy(net.twin(weights, _reference_input(x)), torch.from_numpy(y))
    expected = _sharpness(main, weights)
    # A previous microbatch has already accumulated gradients. Neither read
    # nor replace them while differentiating the current batch's loss.
    for p in net.weights:
        p.grad = backend.xp.full_like(p.data, 7.)
    inputs = _input(x, tracked=False)
    penalty = reg.SharpnessAware(0.2, with_layer, detach)
    actual = penalty.batch_loss(net, inputs, _labels(y), net(inputs), CrossEntropy(eps=0))
    assert actual.requires_grad == (not detach)
    if detach:
        assert_close_torch(actual, expected)
    else:
        _check(actual, expected, net.weights, weights)
    for p in net.weights:
        assert (p.grad == 7.).all()


@pytest.mark.parametrize("owner", ["parameter", "layer", "untracked"])
def test_sharpness_excludes_frozen_master(lunar, owner):
    # Direct use of the master keeps the path even when to_compute would detach.
    layer = Dense(2)
    layer.initialize((2,))
    layer.W.data[...] = [[1., -2.], [3., 1.]]
    layer.b.data[...] = 0.5
    other = Dense(2)
    net = Sequential(layer, other)
    other.initialize((2,))
    other.W.data[...] = 2.
    if owner == "untracked":
        layer.W.requires_grad = False
    else:
        (layer if owner == "layer" else layer.W).frozen = True
    preds = layer.W.master ** 2 + layer.b.master ** 2 + other.W.master ** 2
    penalty = reg.SharpnessAware(0.2, detach=False).batch_loss(
        net, None, None, preds, lambda out, y: ops.sum(out)
    )
    # Each bias is broadcast over two rows, so dL/db = 4b.
    expected = 0.2 * (4 * 4**2 + (0 if owner == "layer" else 2 * 2**2))
    assert penalty.item() == pytest.approx(expected)
    grad, = autograd.grad(penalty, other.W)
    np.testing.assert_allclose(grad.data, 0.2 * 8 * other.W.data)


def _check_sharpness_training(detach, accumulation, **tol):
    values = []

    class RecordSharpness(reg.SharpnessAware):
        def batch_loss(self, *args):
            result = super().batch_loss(*args)
            values.append(result.item())
            return result

    net = _BatchNet(wrap=CheckpointBlock if accumulation > 1 else lambda layer: layer)
    weights = tuple(w.detach().double().requires_grad_() for w in net.torch_weights())
    optimizer = torch.optim.SGD(weights, lr=_LR)
    trainer = Trainer(net, SGD(learning_rate=_LR), CrossEntropy(eps=0))
    trainer.gradient_options["accumulation_steps"] = accumulation
    penalty = RecordSharpness(0.2, detach=detach)
    trainer.regularization(penalty if accumulation == 1 else reg.L2(0.1) + penalty)
    x, y = net.data(5)
    batches = []
    expected = []
    for group in range(0, 5, accumulation):
        size = min(5 - group, accumulation)
        optimizer.zero_grad()
        for i in range(group, group + size):
            sl = slice(i * _BATCH, (i + 1) * _BATCH)
            batches.append((_input(x[sl], tracked=False), _labels(y[sl])))
            main = F.cross_entropy(net.twin(weights, torch.from_numpy(x[sl])), torch.from_numpy(y[sl]))
            norm = _sharpness(main, weights)
            expected.append(norm.item())
            loss = main + (norm.detach() if detach else norm)
            if accumulation > 1:
                loss = loss + 0.05 * sum(w.square().sum() for w in weights[::2])
            (loss / size).backward()
        optimizer.step()

    trainer.train(batches)
    assert trainer.trained_steps == (5 if accumulation == 1 else 3)
    for p, ref in zip(net.weights, weights, strict=True):
        assert_close_torch(p.data, ref, **tol)
    np.testing.assert_allclose(values, expected, **tol)


@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_sharpness_trainer(lunar, detach, accumulation):
    _check_sharpness_training(detach, accumulation, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("scale", [16, 2 ** 15])
def test_sharpness_trainer_amp(lunar, gpu, detach, scale):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(scale)
    _check_sharpness_training(detach, 2, **_AMP)
    assert amp.STATE.scaler.scale == scale


def test_sharpness_needs_batch_as_layer_regularizer(lunar):
    net = _BatchNet()
    net.hidden.regularizer = reg.SharpnessAware(detach=False)
    x, y = net.data()
    with pytest.raises(TypeError, match="SharpnessAware"):
        Trainer(net, SGD(0.1), CrossEntropy()).train([(_input(x, tracked=False), _labels(y))])


# =====================================================================
# 9. Local weight penalties next to a single batch penalty (K-1035)
# =====================================================================

_BATCH_PENALTIES = {
    "jacobian": lambda: reg.Jacobian(0.2),
    "hessian": lambda: reg.HessianTrace(0.2, probes=2),
    "sharpness": lambda: reg.SharpnessAware(0.2, detach=False),
}


def _set_local_penalties(net):
    """Put L2 on the hidden layer, on its weight and on the weight of the head."""
    net.hidden.regularizer = reg.L2(0.4)
    net.hidden.W.regularizer = reg.L2(0.1)
    net.out.W.regularizer = reg.L2(0.3)


def _local_reference(weights, mode):
    # The parameter penalty replaces that of its layer, or both add up. The hidden
    # bias has only the layer penalty and the bias of the head has none.
    hidden = 0.1 if mode == "override" else 0.1 + 0.4
    terms = ((hidden, weights[0]), (0.4, weights[1]), (0.3, weights[2]))
    return sum(0.5 * lam * w.square().sum() for lam, w in terms)


def _check_local_penalties(name, mode, accumulation, **tol):
    net = _BatchNet()
    _set_local_penalties(net)
    weights = tuple(w.detach().double().requires_grad_() for w in net.torch_weights())
    optimizer = torch.optim.SGD(weights, lr=_LR)
    trainer = Trainer(net, SGD(learning_rate=_LR), CrossEntropy(eps=0))
    trainer.gradient_options["accumulation_steps"] = accumulation
    penalty = reg.Jacobian(0.2, combine_mode=mode) if name == "jacobian" else _BATCH_PENALTIES[name]()
    penalty.combine_mode = mode
    trainer.regularization(penalty)

    count = 2 * accumulation + 1  # The last group is short when accumulation > 1.
    x, y = net.data(count)
    batches = []
    backend.xp.random.seed(_SEED)
    for i in range(count):
        sl = slice(i * _BATCH, (i + 1) * _BATCH)
        batches.append((_input(x[sl], tracked=False), _labels(y[sl])))
        tx, ty = torch.from_numpy(x[sl]), torch.from_numpy(y[sl])
        main = F.cross_entropy(net.twin(weights, tx), ty)
        if name == "sharpness":
            term = _sharpness(main, weights)
        else:
            probes = _draw_probes([w.shape for w in weights], 2) if name == "hessian" else None
            term = 0.2 * _reference_penalty(name, net, weights, tx, ty, probes)
        group_size = min(accumulation, count - i // accumulation * accumulation)
        ((main + term + _local_reference(weights, mode)) / group_size).backward()
        if (i + 1) % accumulation == 0 or i + 1 == count:
            optimizer.step()
            optimizer.zero_grad()

    backend.xp.random.seed(_SEED)
    trainer.train(batches)
    assert trainer.trained_steps == 3
    assert trainer.regularizer is penalty
    for p, expected in zip(net.weights, weights, strict=True):
        assert_close_torch(p.data, expected, **tol)


@pytest.mark.xfail(strict=True, reason="K-1035")
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("mode", ["override", "additive"])
@pytest.mark.parametrize("name", list(_BATCH_PENALTIES))
def test_local_penalties_next_to_one_batch_penalty(lunar, name, mode, accumulation):
    _check_local_penalties(name, mode, accumulation, rtol=1e-10, atol=1e-12)


@pytest.mark.xfail(strict=True, reason="K-1035")
@pytest.mark.gpu
def test_local_penalties_next_to_one_batch_penalty_amp(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1024)
    _check_local_penalties("jacobian", "additive", 2, **_AMP)
    assert amp.STATE.scaler.scale == 1024


@pytest.mark.parametrize("direct", ["call", "batch_loss"])
@pytest.mark.parametrize("name", list(_BATCH_PENALTIES))
def test_direct_batch_penalty_excludes_local_penalties(lunar, name, direct):
    net, loss_fn = _Net(), CrossEntropy(eps=0)
    x, y = net.data()
    weights = net.torch_weights()
    main = F.cross_entropy(net.twin(weights, torch.from_numpy(x)), torch.from_numpy(y))
    backend.xp.random.seed(_SEED)
    if name == "sharpness":
        expected = _sharpness(main, weights)
    else:
        probes = _draw_probes([w.shape for w in weights], 2) if name == "hessian" else None
        expected = 0.2 * _reference_penalty(name, net, weights, torch.from_numpy(x), torch.from_numpy(y), probes)

    _set_local_penalties(net)
    penalty, inputs, labels = _BATCH_PENALTIES[name](), _input(x), _labels(y)
    preds = net(inputs)
    backend.xp.random.seed(_SEED)
    if direct == "batch_loss":
        actual = penalty.batch_loss(net, inputs, labels, preds, loss_fn)
    elif name == "hessian":
        actual = penalty(net, loss_fn, inputs, labels)
    else:
        if name == "sharpness":
            loss_fn(preds, labels).backward()
        actual = penalty(net)
    assert_close_torch(actual, expected)
