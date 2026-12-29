"""Weight parametrizations against PyTorch, including grouped LunarLearn kernels."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from lunarlearn.amp import amp
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn import layers
from lunarlearn.nn.layers import Conv2D, Dense
from lunarlearn.nn.layers.spectralnorm import SpectralNorm as Wrapper
from lunarlearn.nn.normalization import SpectralNorm, WeightNorm
from lunarlearn.nn.optim.optimizers.sgd import SGD
from tests.helpers import assert_close_torch, numeric_grad, to_torch

_CASES = ["dense", "transposed", "conv"]
_MODES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu), pytest.param("amp", marks=pytest.mark.gpu)]

_PAIRS = [
    pytest.param(case, cls)
    for case in _CASES for cls in (WeightNorm, SpectralNorm)
]


def _layer(case):
    if case == "conv":
        return Conv2D(6, (2, 3), groups=2)
    return Dense(3, transpose_weight=case == "transposed")


def _shapes(case):
    if case == "conv":
        return [(2, 4, 4, 5), (1, 4, 2, 3)]
    return [(2, 4), (1, 4)]


def _configured(case, cls):
    dim = 0 if case == "dense" else 1
    options = dict(dim=dim)
    if cls is SpectralNorm:
        options["n_iter"] = 2
    return _layer(case).set_param("W", normalization=(cls, options))


def _reference(layer, dim, iterations):
    """Keep torch leaves independent of LunarLearn, even after an SGD update."""
    ref = torch.nn.Module()
    weight = to_torch(layer.W)
    ref.bias = torch.nn.Parameter(to_torch(layer.b))
    norm = layer.W.normalization
    if isinstance(norm, WeightNorm):
        ref.weight = torch.nn.Parameter(weight)
        weight_norm(ref, dim=dim)
        g = ref.parametrizations.weight.original0
        assert_close_torch(norm.g, g)
        # A nontrivial scale distinguishes g*v/||v|| from an identity map.
        with torch.no_grad():
            g.mul_(torch.tensor([0.6, -1.3, 0.9], dtype=g.dtype).reshape_as(g))
        norm.g.data[...] = backend.xp.asarray(g.detach().numpy())
    else:
        # torch updates the left vector first. On M.T its right vector is
        # LunarLearn's u, so one step computes v = unit(M.T @ u), then u.
        matrix = weight.flatten(0, 1).flatten(1) if dim == (0, 1) else weight.movedim(dim, 0).flatten(1)
        assert norm.u.data.size == matrix.shape[0]
        ref.weight = torch.nn.Parameter(matrix.T.contiguous())
        spectral_norm(ref, n_power_iterations=iterations)
        ref.parametrizations.weight[0]._v.copy_(to_torch(norm.u).flatten())
    return ref


def _layout(layer, value, dim):
    if isinstance(layer.W.normalization, WeightNorm):
        return value
    shape = layer.W.shape
    if dim == (0, 1):
        return value.T.reshape(shape)
    return value.T.reshape(shape[dim], *shape[:dim], *shape[dim + 1:]).movedim(0, dim)


def _torch_forward(layer, ref, x, dim):
    weight = _layout(layer, ref.weight, dim)
    if isinstance(layer, Conv2D):
        return F.conv2d(x, weight.flatten(0, 1), ref.bias.flatten(), groups=layer.groups)
    return F.linear(x, weight.T if layer.transpose_weight else weight, ref.bias.flatten())


def _check_parameters(layer, ref, dim, tol, *, gradients):
    weights = ref.parametrizations.weight
    norm = layer.W.normalization
    pairs = [(layer.b, ref.bias)]
    if isinstance(norm, WeightNorm):
        pairs.extend([(layer.W, weights.original1), (norm.g, weights.original0)])
    else:
        pairs.append((layer.W, weights.original))
        assert_close_torch(norm.u.data.ravel(), weights[0]._v, **tol)
    for param, target in pairs:
        actual, expected = (param.grad, target.grad) if gradients else (param.data, target)
        assert isinstance(actual, backend.xp.ndarray) and actual.dtype == backend.DTYPE
        if param is layer.W:
            expected = _layout(layer, expected, dim)
        assert_close_torch(actual, expected, **tol)


def _compare(model, layer, case, iterations, *, train=False, mixed=False):
    dim = 0 if case == "dense" else 1
    if model is not layer and case == "conv":
        dim = (0, 1)
    ref = _reference(layer, dim, iterations)
    tol = dict(atol=5e-3, rtol=5e-3) if mixed else {}
    if train:
        opt = SGD(learning_rate=0.05)
        torch_opt = torch.optim.SGD(ref.parameters(), lr=0.05)
    rng = np.random.default_rng(42)
    shapes = _shapes(case)
    for step in range(5 if train else 2):
        model.zero_grad()
        ref.zero_grad()
        x = Tensor(rng.normal(size=shapes[step % 2]).astype(backend.DTYPE), requires_grad=True)
        tx = to_torch(x, requires_grad=True)
        expected = _torch_forward(layer, ref, tx, dim)
        with amp.autocast() if mixed else nullcontext():
            actual = model(x)
        assert actual.device == backend.get_device()
        if mixed:
            assert actual.dtype == np.float16
        assert_close_torch(actual, expected, **tol)
        values = rng.normal(size=actual.shape).astype(backend.DTYPE)
        if train:
            target = Tensor(values)
            loss = ((actual - target) ** 2).mean()
            reference_loss = F.mse_loss(expected, to_torch(target))
            assert_close_torch(loss, reference_loss, **tol)
            loss.backward()
            reference_loss.backward()
        else:
            actual.backward(backend.xp.asarray(values))
            expected.backward(to_torch(values))
        assert isinstance(x.grad, backend.xp.ndarray)
        assert_close_torch(x.grad, tx.grad, **tol)
        _check_parameters(layer, ref, dim, tol, gradients=True)
        if train:
            opt.step(model.parameters())
            torch_opt.step()
        _check_parameters(layer, ref, dim, tol, gradients=False)


def _set_mode(mode, monkeypatch):
    if mode != "cpu":
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
        backend.xp.random.seed(997)
    if mode == "amp":
        monkeypatch.setattr(amp, "STATE", amp._AmpState())
        backend.set_mixed_precision(True)


@pytest.mark.parametrize("case,cls", _PAIRS)
@pytest.mark.parametrize("mode", _MODES[:2])
def test_forward_backward(lunar, monkeypatch, cls, case, mode):
    _set_mode(mode, monkeypatch)
    layer = _configured(case, cls)
    layer.initialize(_shapes(case)[0][1:])
    _compare(layer, layer, case, 2)


@pytest.mark.slow
@pytest.mark.parametrize("case,cls", _PAIRS)
@pytest.mark.parametrize("mode", _MODES)
def test_five_steps(lunar, monkeypatch, cls, case, mode):
    _set_mode(mode, monkeypatch)
    layer = _configured(case, cls)
    layer.initialize(_shapes(case)[0][1:])
    _compare(layer, layer, case, 2, train=True, mixed=mode == "amp")


@pytest.mark.parametrize("case,unit_axes", [("dense", (0,)), ("transposed", (1,)), ("conv", (0, 1))])
def test_weight_parameters(lunar, case, unit_axes):
    layer = _configured(case, WeightNorm)
    layer.initialize(_shapes(case)[0][1:])
    v = layer.W
    norm = v.normalization
    assert getattr(norm, "v", None) in (None, v)
    assert v.unit_axes == unit_axes and norm.g.unit_axes == ()
    assert len(v.parameters()) == 2 and set(v.parameters()) == {v, norm.g}
    assert len(layer.parameters()) == 3 and set(layer.parameters()) == {v, norm.g, layer.b}


def test_weight_zero_row(lunar):
    v = Parameter([[0., 0.], [3., 4.]])
    norm = WeightNorm(v, epsilon=1e-6)
    norm.g.data[0] = 2
    result = v.to_compute()
    result.sum().backward()
    np.testing.assert_array_equal(result.data[0], [0., 0.])
    for array in (result.data, norm.g.grad, v.grad):
        assert np.isfinite(array).all()


@pytest.mark.parametrize("columns", [2, 3])
def test_spectral_gradient(lunar, columns):
    # On a nonsymmetric square matrix swapping u and v is shape-compatible.
    w = np.array([[2., -1., 0.5], [1., 0.2, 3.]])[:, :columns]
    g = np.array([[0.7, -2., 1.], [2., 0.3, -1.]])[:, :columns]
    param = Parameter(w.copy())
    norm = SpectralNorm(param, epsilon=1e-14)
    start = np.array([0.6, 0.8])
    norm.u.data[...] = start.reshape(norm.u.shape)
    v = w.T @ start
    v /= np.linalg.norm(v)
    u = w @ v
    u /= np.linalg.norm(u)
    sigma = u @ w @ v
    result = param.to_compute()
    assert_close_torch(result, w / sigma)
    result.backward(g)
    # The iteration is outside the graph. Perturb W with both vectors fixed.
    expected = (g - np.vdot(g, w / sigma) * np.outer(u, v)) / sigma
    numeric, = numeric_grad(lambda a: np.vdot(g, a / (u @ a @ v)), w)
    assert_close_torch(param.grad, expected)
    assert_close_torch(param.grad, numeric)
    assert not norm.u.requires_grad and norm.u.grad is None


@pytest.mark.parametrize("groups", [1, 2])
def test_conv_singular_value(lunar, groups):
    layer = Conv2D(3 * groups, (2, 3), groups=groups)
    layer.initialize((4, 4, 5))
    w = layer.W
    # Give the leading singular value a clear gap even for grouped filters.
    w.data[:, 0] *= 3
    norm = SpectralNorm(w, dim=1, n_iter=64)
    assert norm.u.data.size == 3
    matrix = to_torch(w).movedim(1, 0).flatten(1)
    sigma = torch.linalg.svdvals(matrix)[0]
    assert_close_torch(w.to_compute(), to_torch(w) / sigma)


def _check_iterations(model, layer):
    norm = layer.W.normalization
    w = layer.W.data
    u = np.array([0.6, 0., 0.8])
    norm.u.data[...] = u.reshape(norm.u.shape)
    x = Tensor(np.ones((2, 4)))
    for training in (True, False, False, True):
        if training:
            model.train()
            v = w.T @ u
            v /= np.linalg.norm(v)
            u = w @ v
            u /= np.linalg.norm(u)
        else:
            model.eval()
        result = model(x)
        assert_close_torch(norm.u.data.ravel(), u)
        result.sum().backward()
        assert_close_torch(norm.u.data.ravel(), u)


# Once the array product works, K-576 updates u even during evaluation.
def test_power_iteration_train_eval(lunar):
    layer = Dense(3).set_param("W", normalization=SpectralNorm)
    layer.initialize((4,))
    _check_iterations(layer, layer)


@pytest.mark.parametrize("cls", [pytest.param(WeightNorm), SpectralNorm])
def test_parameter_settings(lunar, cls):
    layer = Dense(3).set_param("W", frozen=True, decay_exempt=True, lr_scale=0.25, normalization=cls)
    layer.initialize((4,))
    for param in layer.W.parameters():
        assert param.frozen and param.decay_exempt and param.lr_scale == 0.25


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
def test_lazy_restore(lunar, case, cls):
    _check_restore(lambda: _configured(case, cls), case)


def _check_restore(make, case):
    model = make()
    first, second = _shapes(case)
    x = Tensor(np.random.randn(*second))
    with backend.no_grad():
        model(Tensor(np.random.randn(*first)))
        state = model.state_dict()
        expected = model(x)
        restored = make()
        restored.load_state_dict(state)
        assert_close_torch(restored(x), expected)


def _populated(cls):
    # Load directly into initialized parameters as well. Lazy state takes a
    # defensive copy before normalization.load_state_dict sees the arrays.
    layer = Dense(3).set_param("W", normalization=cls)
    layer.initialize((4,))
    for i, p in enumerate(layer.parameters(), 1):
        p.grad = backend.xp.full_like(p.data, i + 0.25)
    return layer


def _arrays(layer):
    for p in layer.parameters():
        yield p.data
        yield p.grad
    if isinstance(layer.W.normalization, SpectralNorm):
        yield layer.W.normalization.u.data


@pytest.mark.parametrize("cls", [pytest.param(WeightNorm), SpectralNorm])
def test_independent_loads(lunar, cls):
    source = _populated(cls)
    state = source.state_dict()
    a, b = _populated(cls), _populated(cls)
    for model in (a, b):
        model.zero_grad()
        model.load_state_dict(state)
    for saved, left, right in zip(_arrays(source), _arrays(a), _arrays(b), strict=True):
        assert_close_torch(left, saved)
        assert_close_torch(right, saved)
        assert not np.shares_memory(left, right)
        left[...] = -123
    b.load_state_dict(state)
    for saved, right in zip(_arrays(source), _arrays(b), strict=True):
        assert_close_torch(right, saved)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [
    pytest.param(WeightNorm),
    pytest.param(SpectralNorm),
])
def test_load_across_devices(lunar, gpu, cls):
    source = _populated(cls)
    backend.use_gpu(warmup=False)
    on_gpu = _populated(cls)
    on_gpu.zero_grad()
    on_gpu.load_state_dict(source.state_dict())
    backend.use_cpu()
    restored = _populated(cls)
    restored.zero_grad()
    restored.load_state_dict(on_gpu.state_dict())
    for original, device, host in zip(_arrays(source), _arrays(on_gpu), _arrays(restored), strict=True):
        assert isinstance(device, gpu.ndarray) and isinstance(host, np.ndarray)
        assert_close_torch(device, original)
        assert_close_torch(host, original)


@pytest.mark.gpu
def test_spectral_buffer_transfer(lunar, gpu):
    layer = _populated(SpectralNorm)
    u = layer.W.normalization.u
    expected = u.data.copy()
    assert layer.parameters() == [layer.W, layer.b]
    for device, xp in [("gpu", gpu), ("cpu", np)]:
        layer.to(device)
        assert isinstance(u.data, xp.ndarray)
        assert_close_torch(u, expected)
        saved = layer.state_dict()["W"]["normalization"]["u_data"]
        assert isinstance(saved, xp.ndarray)
        assert_close_torch(saved, expected)


# Review F3.26N-C (D-076): cases the suite above did not pin down.
@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
def test_two_forwards_one_graph(lunar, cls):
    # torch runs the parametrization on every weight access, so each call
    # owns its u and v. The first call's gradient must not see the second u.
    layer = Dense(3).set_param("W", normalization=cls)
    layer.initialize((3,))
    ref = _reference(layer, 0, 1)
    x = Tensor(np.random.randn(2, 3), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    actual = layer(layer(x))
    expected = _torch_forward(layer, ref, _torch_forward(layer, ref, tx, 0), 0)
    assert_close_torch(actual, expected)
    values = np.random.randn(2, 3)
    actual.backward(values)
    expected.backward(to_torch(values))
    assert_close_torch(x.grad, tx.grad)
    _check_parameters(layer, ref, 0, {}, gradients=True)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.xfail(strict=True, reason="K-996")
def test_frozen_weight_keeps_scale(lunar, first):
    settings = dict(normalization=WeightNorm, frozen=True) if first else dict(frozen=True, normalization=WeightNorm)
    layer = Dense(3).set_param("W", **settings)
    layer.initialize((4,))
    g = layer.W.normalization.g
    before = [p.data.copy() for p in (layer.W, g, layer.b)]
    layer(Tensor(np.random.randn(2, 4))).sum().backward()
    assert layer.W.grad is g.grad is None
    SGD(learning_rate=0.5).step(layer.parameters(with_layer=True))
    np.testing.assert_array_equal(layer.W.data, before[0])
    np.testing.assert_array_equal(g.data, before[1])
    assert not np.array_equal(layer.b.data, before[2])


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.xfail(strict=True, reason="K-996")
def test_frozen_direction_trainable_scale(lunar, mode, monkeypatch):
    _set_mode(mode, monkeypatch)
    p = Parameter([[3., 4.], [4., -3.]])
    g = WeightNorm(p).g
    p.frozen = True
    v = to_torch(p.data).requires_grad_(False)
    scale = to_torch(g.data, requires_grad=True)
    expected = scale * F.normalize(v, dim=1)
    with amp.autocast(enabled=mode == "amp"):
        weight = p.to_compute()
    if mode == "amp":
        assert weight.dtype == np.float16
        expected = expected.half()
    weight.sum().backward()
    expected.sum().backward()
    assert_close_torch(weight, expected)
    assert_close_torch(g.grad, scale.grad)
    assert p.grad is None


@pytest.mark.xfail(strict=True, reason="K-996")
def test_frozen_spectral_norm_updates_u(lunar):
    p = Parameter([[3., 0.], [0., 1.]])
    norm = SpectralNorm(p)
    norm.u.data[:] = 1 / np.sqrt(2)
    p.frozen = True
    weight = p.to_compute()
    # One iteration normalizes W W.T u, even when W is constant.
    assert_close_torch(norm.u, np.array([[9.], [1.]]) / np.sqrt(82))
    assert not weight.requires_grad


@pytest.mark.parametrize("wrapped", [False, True])
def test_no_grad_keeps_u(lunar, wrapped):
    from lunarlearn.nn.layers.spectralnorm import SpectralNorm as Wrapper

    layer = Dense(3)
    model = Wrapper(layer) if wrapped else layer.set_param("W", normalization=SpectralNorm)
    x = Tensor(np.random.randn(2, 4))
    with backend.no_grad():
        model(x)
    u = layer.W.normalization.u.data.copy()
    with backend.no_grad():
        model(x)
    assert model.training
    np.testing.assert_array_equal(layer.W.normalization.u.data, u)
    model(x)
    assert not np.allclose(layer.W.normalization.u.data, u)


@pytest.mark.gpu
def test_autocast_master_precision(lunar, monkeypatch):
    # sigma of this weight exceeds the float16 range, while W / sigma does not.
    # Parameter.to_compute normalizes the master copy and casts only the result.
    _set_mode("amp", monkeypatch)
    layer = Dense(3).set_param("W", normalization=(SpectralNorm, dict(n_iter=2)))
    layer.initialize((64,))
    layer.W.data[...] *= 3e4 / abs(layer.W.data).max()
    ref = _reference(layer, 0, 2)
    with amp.autocast():
        result = layer.W.to_compute()
    assert result.dtype == np.float16
    assert_close_torch(result, _layout(layer, ref.weight, 0), atol=2e-3, rtol=2e-3)


def _transpose_formula(weight, scale, u, groups):
    """Treat every (group, output channel) as a separate row."""
    grouped = weight.unflatten(0, (groups, -1))
    rows = grouped.transpose(1, 2).reshape(6, -1)
    if scale is not None:
        rows = scale * rows / rows.norm(dim=1, keepdim=True)
        return rows.reshape_as(grouped.transpose(1, 2)).transpose(1, 2).reshape_as(weight)
    with torch.no_grad():
        v = F.normalize(rows.T @ u, dim=0)
        u.copy_(F.normalize(rows @ v, dim=0))
    return weight / (u @ rows @ v)


def _unit_reference(layer, rank, transpose, groups, formula):
    """Build a CPU oracle in native torch layout with independent SGD leaves."""
    weight = to_torch(layer.W)
    if rank:
        name = f"Conv{'Transpose' if transpose else ''}{rank}d"
        ref = getattr(torch.nn, name)(4, 6, 2, groups=groups, dtype=weight.dtype)
        weight = weight.flatten(0, 1)
    else:
        ref = torch.nn.Linear(4, 6, dtype=weight.dtype)
        if transpose:
            weight = weight.T
    ref.weight = torch.nn.Parameter(weight.contiguous())
    ref.bias = torch.nn.Parameter(to_torch(layer.b).flatten())
    norm = layer.W.normalization
    dim = 1 if rank and transpose else 0
    scale = u = None
    if isinstance(norm, WeightNorm):
        if formula:
            rows = weight.unflatten(0, (groups, -1)).transpose(1, 2).reshape(6, -1)
            ref.scale = torch.nn.Parameter(rows.norm(dim=1, keepdim=True))
            scale, direction = ref.scale, ref.weight
        else:
            weight_norm(ref, dim=dim)
            scale = ref.parametrizations.weight.original0
            direction = ref.parametrizations.weight.original1
        g_shape = (1, 6) if transpose else (6, 1)
        if rank:
            g_shape = (groups, 1, 6 // groups) if transpose else (groups, 6 // groups, 1)
            g_shape += (1,) * rank
        assert norm.g.unit_axes == ()
        assert_close_torch(norm.g, scale.reshape(g_shape))
    else:
        assert norm.u.shape == (6, 1)
        u = to_torch(norm.u).flatten()
        if formula:
            direction = ref.weight
        else:
            # The hook API updates v first, starting from the supplied u.
            torch.nn.utils.spectral_norm(ref, dim=dim)
            ref.weight_u.copy_(u)
            u, direction = ref.weight_u, ref.weight_orig
    return ref, direction, scale, u


_UNIT_CASES = [
    (0, False, 1, False), (0, True, 1, False),
    *((rank, False, groups, False) for rank in (1, 2, 3) for groups in (1, 2)),
    *((rank, True, groups, True) for rank in (1, 2, 3) for groups in (1, 2)),
    *((rank, True, 1, False) for rank in (1, 2, 3)),
]


def _unit_layer(rank, transpose, groups):
    if not rank:
        return Dense(6, transpose_weight=transpose)
    name = f"Conv{rank}D{'Transpose' if transpose else ''}"
    return getattr(layers, name)(6, (2,) * rank, groups=groups)


@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
@pytest.mark.parametrize("rank,transpose,groups,formula", [
    pytest.param(*case) for case in _UNIT_CASES
] + [
    pytest.param(2, False, 2, False, marks=pytest.mark.gpu, id="gpu"),
])
def test_unit_sgd(lunar, request, monkeypatch, cls, rank, transpose, groups, formula):
    if request.node.get_closest_marker("gpu"):
        _set_mode("gpu", monkeypatch)
    layer = _unit_layer(rank, transpose, groups).set_param("W", normalization=cls)
    shape = (4,) + (3,) * rank
    layer.initialize(shape)
    norm = layer.W.normalization
    ref, direction, scale, u = _unit_reference(layer, rank, transpose, groups, formula)
    pairs = [(layer.W, direction), (layer.b, ref.bias)]
    if scale is not None:
        pairs.append((norm.g, scale))
    opt = SGD(learning_rate=0.05)
    torch_opt = torch.optim.SGD(ref.parameters(), lr=0.05)
    for batch in (2, 1):
        layer.zero_grad()
        torch_opt.zero_grad()
        x = Tensor(np.random.randn(batch, *shape).astype(backend.DTYPE), requires_grad=True)
        tx = to_torch(x, requires_grad=True)
        if formula:
            weight = _transpose_formula(direction, scale, u, groups)
            expected = getattr(F, f"conv_transpose{rank}d")(tx, weight, ref.bias, groups=groups)
        else:
            expected = ref(tx)
        y = layer(x)
        assert y.device == backend.get_device()
        assert_close_torch(y, expected)
        (y ** 2).mean().backward()
        expected.square().mean().backward()
        assert_close_torch(x.grad, tx.grad)
        opt.step(layer.parameters())
        torch_opt.step()
        if u is not None:
            assert_close_torch(norm.u.data.ravel(), u)
        for param, target in pairs:
            assert isinstance(param.data, backend.xp.ndarray)
            for actual, value in [(param.grad, target.grad), (param.data, target)]:
                if param is layer.W and not rank and transpose:
                    value = value.T
                assert_close_torch(actual, value.reshape(param.shape))


@pytest.mark.parametrize("rank,transpose,groups", [
    pytest.param(*case[:3]) for case in _UNIT_CASES[:14]
])
def test_unit_wrapper(lunar, rank, transpose, groups):
    direct = _unit_layer(rank, transpose, groups).set_param("W", normalization=SpectralNorm)
    wrapped = Wrapper(_unit_layer(rank, transpose, groups))
    shape = (4,) + (3,) * rank
    direct.initialize(shape)
    wrapped.layer.initialize(shape)
    wrapped.layer.load_state_dict(direct.state_dict())
    x = Tensor(np.random.randn(2, *shape))
    assert_close_torch(wrapped(x), direct(x))
    assert_close_torch(wrapped.u, direct.W.normalization.u)


@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
@pytest.mark.parametrize("axes", [None, pytest.param(())])
def test_bare_units(lunar, cls, axes):
    param = Parameter([[3., 4.], [0., 12.]])
    param.unit_axes = axes
    norm = cls(param)
    if cls is WeightNorm:
        assert_close_torch(norm.g, np.array([[5.], [12.]]) if axes is None else np.array([[13.]]))
    elif axes is None:
        assert norm.u.shape == (2, 1)
    else:
        assert norm.u.shape == (1, 1)
        assert_close_torch(norm(param.master), param.data / 13)


@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
def test_tuple_units(lunar, cls):
    value = np.random.randn(2, 3, 4)
    param = Parameter(value.copy())
    param.unit_axes = (0, 2)
    default = cls(param)
    other = Parameter(value.copy())
    explicit = cls(other, dim=(0, -1))
    if cls is SpectralNorm:
        explicit.u.data[...] = default.u.data
    else:
        assert_close_torch(explicit.g, np.linalg.norm(value, axis=1, keepdims=True))
    assert_close_torch(explicit(other.master), default(param.master))
    if cls is SpectralNorm:
        assert_close_torch(explicit.u, default.u)


@pytest.mark.parametrize("cls", [WeightNorm, SpectralNorm])
@pytest.mark.parametrize("dim", [2, -3, pytest.param((0, 2)), pytest.param((0, -2))])
def test_invalid_unit_dim(lunar, cls, dim):
    with pytest.raises(ValueError, match="dim"):
        cls(Parameter(np.ones((2, 3))), dim=dim)
