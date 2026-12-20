"""Single-layer recurrent contracts, including the reset-before GRU variant."""

import inspect
import weakref
from collections import Counter
from contextlib import nullcontext

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor import RecurrentDropout
from lunarlearn.nn.layers import GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell
from lunarlearn.nn.layers.recurrent_base import RecurrentBase
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

CELLS = (RNNCell, LSTMCell, GRUCell)
LAYERS = (RNN, LSTM, GRU)
DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
INPUTS = {RNNCell: ("Wxh",), LSTMCell: ("Wi", "Wf", "Wo", "Wg"), GRUCell: ("Wz", "Wr", "Wh")}


def _random(*shape):
    return Tensor(np.random.randn(*shape).astype(backend.DTYPE), requires_grad=True)


def _tuple(value):
    return value if isinstance(value, tuple) else (value,)


def _state(cell, n):
    h = _random(n, 4)
    return (h, _random(n, 4)) if isinstance(cell, LSTMCell) else h


def _gru_step(p, x, h, activation=torch.tanh):
    # Both biases contribute to each gate. Reset precedes the recurrent product.
    def gate(key, previous):
        return (x @ p["W" + key] + previous @ p["U" + key]
                + p.get(f"b{key}_ih", 0) + p.get(f"b{key}_hh", 0))

    z = torch.sigmoid(gate("z", h))
    r = torch.sigmoid(gate("r", h))
    return (1 - z) * h + z * activation(gate("h", r * h))


def _reference(cell, p, x, state=None):
    """Return output and final state, keeping each original parameter as a leaf."""
    sequence = x.ndim == 3
    if isinstance(cell, GRUCell):
        h = x.new_zeros(len(x), 4) if state is None else state
        steps = []
        for step in x.unbind(1) if sequence else [x]:
            h = _gru_step(p, step, h)
            steps.append(h)
        return (torch.stack(steps, 1) if sequence else h), h

    if isinstance(cell, LSTMCell):
        cls = torch.nn.LSTM if sequence else torch.nn.LSTMCell
        # PyTorch packs i, f, g, o. LunarLearn stores each gate separately.
        groups = [[prefix + gate for gate in "ifgo"] for prefix in ("W", "U", "b", "ub")]
    else:
        cls = torch.nn.RNN if sequence else torch.nn.RNNCell
        groups = [["Wxh"], ["Whh"], ["bxh"], ["bhh"]]
    options = {"batch_first": True} if sequence else {}
    if isinstance(cell, RNNCell):
        options["nonlinearity"] = cell.activation
    module = cls(3, 4, bias=cell.bias, dtype=x.dtype, **options)
    weights = {}
    for name, keys in zip(("weight_ih", "weight_hh", "bias_ih", "bias_hh"), groups, strict=True):
        if name.startswith("bias") and not cell.bias:
            continue
        packed = torch.cat([p[key].T for key in keys])
        weights[name + ("_l0" if sequence else "")] = packed.flatten() if name.startswith("bias") else packed
    if sequence and state is not None:
        expanded = tuple(s.unsqueeze(0) for s in _tuple(state))
        state = expanded if isinstance(state, tuple) else expanded[0]
    result = torch.func.functional_call(module, weights, (x, state), strict=True)
    if not sequence:
        return result, result
    y, final = result
    return y, tuple(s[0] for s in final) if isinstance(final, tuple) else final[0]


def _compare_and_backward(actual, expected, mixed):
    # Independent upstream gradients exercise both outputs of a memory cell.
    tol = dict(atol=0.005, rtol=0.02) if mixed else {}
    losses = []
    for y, target in zip(_tuple(actual), _tuple(expected), strict=True):
        assert y.device == backend.get_device()
        assert_close_torch(y, target, **tol)
        seed = _random(*y.shape)
        losses.append(((y * seed).sum(), (target * to_torch(seed)).sum()))
    sum(pair[0] for pair in losses).backward()
    sum(pair[1] for pair in losses).backward()
    return tol


def _check(layer, x, state=None, *, mixed=False):
    cell = getattr(layer, "cell", layer)
    layer.zero_grad()
    with amp.autocast() if mixed else nullcontext():
        actual = layer(x) if state is None else layer(x, state)
    if mixed:
        assert all(param.compute.dtype == np.float16 for param in layer.parameters())
    inputs = (x,) if state is None else (x, *_tuple(state))
    refs = [to_torch(t, requires_grad=True) for t in inputs]
    p = {k: to_torch(v, requires_grad=True) for k, v in cell.named_parameters()}
    assert len(p) == len(layer.parameters()) == len(INPUTS[type(cell)]) * (4 if cell.bias else 2)
    ref_state = None if state is None else (tuple(refs[1:]) if isinstance(state, tuple) else refs[1])
    expected, _ = _reference(cell, p, refs[0], ref_state)
    if layer is not cell and not layer.return_sequences:
        expected = expected[:, -1]
    tol = _compare_and_backward(actual, expected, mixed)
    for value, ref in zip(inputs, refs, strict=True):
        assert_close_torch(value.grad, ref.grad, **tol)
    for name, value in cell.named_parameters():
        assert isinstance(value.data, backend.xp.ndarray) and value.data.dtype == backend.DTYPE
        assert_close_torch(value.grad, p[name].grad, **tol)


@pytest.mark.parametrize("cls", CELLS)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("ops_backend", DEVICES, indirect=True)
def test_cell_gradients(ops_backend, cls, bias):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    cell = cls(4, bias=bias)
    cell.initialize((3,))
    for n in (3, 1):
        _check(cell, _random(n, 3), _state(cell, n))


@pytest.mark.parametrize("cls", CELLS)
def test_lazy_cell_and_restore(lunar, cls):
    cell = cls(4)
    name = INPUTS[cls][0]
    cell.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.25)
    x, state = _random(2, 3), _state(cell, 2)
    expected = cell(x, state)
    param = getattr(cell, name)
    assert param.frozen and param.decay_exempt and param.lr_scale == 0.25
    clone = cls(4)
    clone.load_state_dict(cell.state_dict())
    for y, target in zip(_tuple(clone(x, state)), _tuple(expected), strict=True):
        assert_close_torch(y, target)


@pytest.mark.parametrize("cls", CELLS)
@pytest.mark.parametrize("mode,variance,uniform", [("he", 2, False), ("lecun", 1, True)])
def test_input_fan(lunar, cls, mode, variance, uniform):
    cell = cls(64, w_init=mode, uniform=uniform, gain=1.5)
    cell.initialize((256,))
    std = 1.5 * np.sqrt(variance / 256)
    for name in INPUTS[cls]:
        w = getattr(cell, name).data
        assert w.shape == (256, 64)
        assert w.std() == pytest.approx(std, rel=0.04)
        if uniform:
            assert np.abs(w).max() <= np.sqrt(3) * std


@pytest.mark.parametrize("cls", [LSTMCell, GRUCell])
def test_candidate_activation(lunar, cls):
    if "activation" not in inspect.signature(cls).parameters:
        return
    cell = cls(4, activation="relu")
    cell.initialize((3,))
    x, h, c = _random(2, 3), _random(2, 4), _random(2, 4)
    p = {k: to_torch(v) for k, v in cell.named_parameters()}
    tx, th = to_torch(x), to_torch(h)
    if cls is GRUCell:
        assert_close_torch(cell(x, h), _gru_step(p, tx, th, torch.relu))
    else:
        def gate(k):
            return tx @ p["W" + k] + th @ p["U" + k] + p["b" + k] + p["ub" + k]

        new_c = gate("f").sigmoid() * to_torch(c) + gate("i").sigmoid() * gate("g").relu()
        out, memory = cell(x, (h, c))
        assert_close_torch(memory, new_c)
        assert_close_torch(out, gate("o").sigmoid() * new_c.tanh())


@pytest.mark.parametrize("bias", [1.0, -0.75])
def test_forget_bias(lunar, bias):
    cell = LSTMCell(4, forget_bias=bias)
    cell.initialize((3,))
    np.testing.assert_allclose(cell.bf.data + cell.ubf.data, bias)


# All K-061 cases hit K-296 next, then K-369 when unrolling the LSTM state pair.
@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("options", [{}, {"bias": False}, {"return_sequences": True, "zero_bias": False}])
@pytest.mark.parametrize("ops_backend", DEVICES, indirect=True)
def test_sequence(ops_backend, cls, options):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    if options.get("return_sequences"):
        options = dict(options, gain=0.75, uniform=True, w_init="xavier")
        if cls is RNN:
            options["activation"] = "relu"
    layer = cls(4, **options)
    for name in ("activation", "gain", "uniform", "w_init"):
        if name in options:
            assert getattr(layer.cell, name) == options[name]
    assert layer.cell.bias == options.get("bias", True)
    assert layer.cell.zero_bias == options.get("zero_bias", True)
    _check(layer, _random(2, 6, 3))
    params = layer.parameters()
    _check(layer, _random(1, 1, 3))
    assert all(a is b for a, b in zip(params, layer.parameters(), strict=True))


def test_sequence_forget_bias(lunar):
    layer = LSTM(4, forget_bias=2.5)
    layer(_random(2, 6, 3))
    np.testing.assert_allclose(layer.cell.bf.data + layer.cell.ubf.data, 2.5)


@pytest.mark.parametrize("cls", LAYERS)
def test_sequence_restore(lunar, cls):
    layer = cls(4)
    name = INPUTS[type(layer.cell)][0]
    layer.cell.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.25)
    x = _random(2, 6, 3)
    y = layer(x)
    w = getattr(layer.cell, name)
    assert w.frozen and w.decay_exempt and w.lr_scale == 0.25
    clone = cls(4)
    clone.load_state_dict(layer.state_dict())
    assert_close_torch(clone(x), y)


@pytest.mark.parametrize("cls", CELLS)
def test_explicit_state(lunar, cls):
    layer = RecurrentBase(cls, 4, return_sequences=True)
    layer.initialize((6, 3))
    x, state = _random(2, 6, 3), _state(layer.cell, 2)
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    initial = tuple(map(to_torch, state)) if isinstance(state, tuple) else to_torch(state)
    expected, final = _reference(layer.cell, p, to_torch(x), initial)
    full, end = layer(x, initial_state=state, return_state=True)
    left, middle = layer(x[:, :2], initial_state=state, return_state=True)
    right, last = layer(x[:, 2:], initial_state=middle, return_state=True)
    assert_close_torch(full, expected)
    assert_close_torch(left, expected[:, :2])
    assert_close_torch(right, expected[:, 2:])
    for a, b, target in zip(_tuple(end), _tuple(last), _tuple(final), strict=True):
        assert_close_torch(a, target)
        assert_close_torch(b, target)


@pytest.mark.parametrize("cls", LAYERS)
def test_stateful_reset(lunar, cls):
    layer = cls(4, return_sequences=True, stateful=True)
    x = _random(2, 6, 3)
    left = layer(x[:, :2])
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    expected, _ = _reference(layer.cell, p, to_torch(x))
    assert_close_torch(left, expected[:, :2])
    assert_close_torch(layer(x[:, 2:]), expected[:, 2:])
    layer.reset_state()
    assert_close_torch(layer(x), expected)
    layer.reset_state(batch_size=2)
    assert_close_torch(layer(x), expected)


def _check_cache(layer, x, snapshot, monkeypatch):
    steps = []
    forward = layer.cell.forward

    def track_step(*args, **kwargs):
        result = forward(*args, **kwargs)
        steps.extend(weakref.ref(t) for t in _tuple(result))
        return result

    monkeypatch.setattr(layer.cell, "forward", track_step)
    with backend.no_grad():
        y = layer(x)
    if snapshot:
        assert {"x_cache", "h_cache", "h_state", "c_state"}.isdisjoint(layer.state_dict())
    else:
        refs = weakref.ref(x), weakref.ref(y)
        del x, y
        assert steps and all(ref() is None for ref in [*refs, *steps])


@pytest.mark.parametrize("snapshot", [True, False])
def test_batch_lifetime(lunar, snapshot, monkeypatch):
    layer = RecurrentBase(RNNCell, 4)
    layer.initialize((6, 3))
    _check_cache(layer, _random(2, 6, 3), snapshot, monkeypatch)


@pytest.mark.parametrize("prob", [-0.1, 0, 1.1])
def test_dropout_probability(lunar, prob):
    with pytest.raises(ValueError):
        RecurrentDropout((3, 4), prob)


@pytest.mark.parametrize("training,prob", [(True, 0.5), (False, 0.5), (True, 1.0)])
def test_fixed_mask(lunar, training, prob):
    drop = RecurrentDropout((8, 16), prob, training)
    a = Tensor(np.ones((8, 16)), requires_grad=True)
    first = drop(a).data.copy()
    if training and prob < 1:
        assert set(np.unique(first)) == {0, 1 / prob}
        assert not np.array_equal(first, RecurrentDropout(a.shape, prob)(a).data)
    else:
        np.testing.assert_array_equal(first, a.data)
    for t in range(2, 7):
        np.testing.assert_array_equal(drop(a * t).data, first * t)
    drop(a).sum().backward()
    np.testing.assert_array_equal(a.grad, first)


@pytest.mark.parametrize("ops_backend,active", [
    pytest.param("cpu", False),
    pytest.param("gpu", False, marks=pytest.mark.gpu),
    pytest.param("gpu", True, marks=pytest.mark.gpu),
], indirect=["ops_backend"])
def test_mask_precision(ops_backend, active, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    with amp.autocast() if active else nullcontext():
        drop = RecurrentDropout((3, 4), 0.9)
    dtype = np.float16 if active else np.float32
    assert drop.mask.dtype == drop.scale.dtype == dtype
    assert drop.scale.item() == dtype(1 / 0.9)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_mask_after_autocast(ops_backend, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    with amp.autocast():
        RecurrentDropout((3, 4), 0.9)
    # Loss scaling may still be active after leaving the casting context.
    outside = RecurrentDropout((3, 4), 0.9)
    assert outside.mask.dtype == outside.scale.dtype == np.float32


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("cls", LAYERS)
def test_sequence_autocast(ops_backend, cls, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    _check(cls(4, return_sequences=True), _random(2, 6, 3), mixed=True)


@pytest.mark.slow
@pytest.mark.parametrize("cls", [LSTM, GRU])
def test_marked_sum(lunar, cls):
    from lunarlearn.nn.optim.optimizers.adam import Adam

    # The final two steps contain only distractors.
    values = np.random.uniform(-0.4, 0.4, (64, 6))
    marks = np.zeros_like(values)
    marks[np.arange(64), np.random.randint(2, size=64)] = 1
    marks[np.arange(64), np.random.randint(2, 4, size=64)] = 1
    x = Tensor(np.stack([values, marks], axis=-1))
    target = Tensor((marks * values).sum(axis=1))
    layer, opt = cls(12), Adam(learning_rate=0.03)
    losses = []
    for _ in range(120):
        layer.zero_grad()
        error = layer(x)[:, 0] - target
        loss = (error * error).mean()
        losses.append(loss.item())
        loss.backward()
        opt.step(layer.parameters())
    assert np.mean(losses[-10:]) < 0.15 * np.mean(losses[:10])


@pytest.mark.parametrize("cls", [RNNCell, GRUCell])
def test_stateless_batches(lunar, cls):
    layer = RecurrentBase(cls, 4)
    layer.initialize((6, 3))
    layer(_random(2, 6, 3))
    x = _random(2, 6, 3)
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    expected, _ = _reference(layer.cell, p, to_torch(x))
    assert_close_torch(layer(x), expected[:, -1])


def _check_sequence_mask(layer, x, monkeypatch):
    masks = []
    call = RecurrentDropout.__call__

    def observe(drop, h):
        masks.append(drop.mask.data.copy())
        return call(drop, h)

    monkeypatch.setattr(RecurrentDropout, "__call__", observe)
    layer(x)
    assert len(masks) == x.shape[1]
    assert set(np.unique(masks[0])) == {0, 1}
    for mask in masks[1:]:
        np.testing.assert_array_equal(mask, masks[0])


def test_sequence_mask(lunar, monkeypatch):
    layer = RecurrentBase(RNNCell, 16, recurrent_keep_prob=0.5)
    layer.initialize((6, 3))
    _check_sequence_mask(layer, _random(4, 6, 3), monkeypatch)


# F3.15N-C: gradient through the returned state, dropout path and stored-state boundaries.
@pytest.mark.parametrize("cls", CELLS)
def test_returned_state_gradient(lunar, cls):
    layer = RecurrentBase(cls, 4)
    layer.initialize((5, 3))
    x, state = _random(2, 5, 3), _state(layer.cell, 2)
    inputs = (x, *_tuple(state))
    refs = [to_torch(t, requires_grad=True) for t in inputs]
    p = {k: to_torch(v, requires_grad=True) for k, v in layer.cell.named_parameters()}
    _, final = layer(x, initial_state=state, return_state=True)
    ref_state = tuple(refs[1:]) if isinstance(state, tuple) else refs[1]
    _, expected = _reference(layer.cell, p, refs[0], ref_state)
    # Only the final state reaches the loss, including the LSTM memory c.
    _compare_and_backward(final, expected, False)
    for value, ref in zip(inputs, refs, strict=True):
        assert_close_torch(value.grad, ref.grad)
    for name, value in layer.cell.named_parameters():
        assert_close_torch(value.grad, p[name].grad)


@pytest.mark.parametrize("cls", LAYERS)
def test_dropout_masks_hidden_only(lunar, cls, monkeypatch):
    layer = cls(4, return_sequences=True, recurrent_keep_prob=0.5)
    masks = []
    call = RecurrentDropout.__call__

    def observe(drop, h):
        masks.append(drop.mask.data.copy())
        return call(drop, h)

    monkeypatch.setattr(RecurrentDropout, "__call__", observe)
    x = _random(3, 5, 3)
    y = layer(x)
    assert len(masks) == 5
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    zeros = torch.zeros(3, 4, dtype=torch.float64)
    state = (zeros, zeros.clone()) if cls is LSTM else zeros
    expected = []
    for t, mask in enumerate(masks):
        # Inverted dropout scales kept units by 1 / keep_prob. LSTM memory c is never masked.
        keep = torch.from_numpy(mask) / 0.5
        dropped = (state[0] * keep, state[1]) if cls is LSTM else state * keep
        state, _ = _reference(layer.cell, p, to_torch(x)[:, t], dropped)
        expected.append(state[0] if cls is LSTM else state)
    assert_close_torch(y, torch.stack(expected, 1))


@pytest.mark.parametrize("cls", LAYERS)
def test_eval_disables_dropout(lunar, cls):
    layer = cls(4, return_sequences=True, recurrent_keep_prob=0.5)
    layer.eval()
    x = _random(3, 5, 3)
    y = layer(x)
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    expected, _ = _reference(layer.cell, p, to_torch(x))
    assert_close_torch(y, expected)


@pytest.mark.parametrize("cls", LAYERS)
def test_explicit_state_overrides_stored(lunar, cls):
    layer = cls(4, return_sequences=True, stateful=True)
    layer(_random(2, 3, 3))
    x, state = _random(2, 5, 3), _state(layer.cell, 2)
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    initial = tuple(map(to_torch, state)) if isinstance(state, tuple) else to_torch(state)
    expected, _ = _reference(layer.cell, p, to_torch(x), initial)
    assert_close_torch(layer(x, initial_state=state), expected)


@pytest.mark.parametrize("cls", LAYERS)
def test_stateful_truncates_graph(lunar, cls):
    layer = cls(4, return_sequences=True, stateful=True)
    first, second = _random(2, 3, 3), _random(2, 4, 3)
    layer(first)
    stored = tuple(map(to_torch, _tuple(layer.h_state)))
    ref = to_torch(second, requires_grad=True)
    p = {k: to_torch(v, requires_grad=True) for k, v in layer.cell.named_parameters()}
    expected, _ = _reference(layer.cell, p, ref, stored if cls is LSTM else stored[0])
    _compare_and_backward(layer(second), expected, False)
    # The stored state is a constant, so nothing flows back into the previous batch.
    assert first.grad is None
    assert_close_torch(second.grad, ref.grad)
    for name, value in layer.cell.named_parameters():
        assert_close_torch(value.grad, p[name].grad)


# F3.15a: runtime state and the lifetime of compute weights.
@pytest.mark.parametrize("cls", LAYERS)
def test_stateful_checkpoint(lunar, cls):
    source, target = (cls(4, stateful=True, return_sequences=True) for _ in range(2))
    source(_random(2, 2, 3))
    target(_random(5, 2, 3))
    stored = tuple(to_torch(t) for t in _tuple(target.h_state))
    checkpoint = source.state_dict()
    target.load_state_dict(checkpoint)
    assert {"h_state", "c_state"}.isdisjoint(checkpoint)
    x = _random(5, 3, 3)
    p = {k: to_torch(v) for k, v in source.cell.named_parameters()}
    expected, _ = _reference(source.cell, p, to_torch(x), stored if cls is LSTM else stored[0])
    assert_close_torch(target(x), expected)


@pytest.mark.parametrize("cls", LAYERS)
def test_legacy_state(lunar, cls):
    layer = cls(4, stateful=True)
    h = _random(2, 4).state_dict()
    layer.load_state_dict({"h_state": (h, h) if cls is LSTM else h})
    assert "h_state" not in getattr(layer, "_pending_state", {})
    assert "h_state" not in layer.state_dict()


@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("batch,reset", [(1, False), (2, False), (2, True)])
def test_stored_shape(lunar, cls, batch, reset):
    layer = cls(4, stateful=True)
    if reset:
        layer.reset_state(batch)
    else:
        layer(_random(batch, 2, 3))
    with pytest.raises(ValueError) as error:
        layer(_random(3, 2, 3))
    assert all(part in str(error.value) for part in (str((batch, 4)), "(3, 4)", "reset_state()"))


@pytest.mark.parametrize("cls,index", [(RNN, 0), (GRU, 0), (LSTM, 0), (LSTM, 1)])
@pytest.mark.parametrize("shape", [(1, 4), (2, 4), (3, 1)])
def test_initial_shape(lunar, cls, index, shape):
    layer = cls(4)
    states = list(_tuple(_state(layer.cell, 3)))
    states[index] = _random(*shape)
    with pytest.raises(ValueError) as error:
        layer(_random(3, 2, 3), initial_state=tuple(states) if cls is LSTM else states[0])
    assert str(shape) in str(error.value) and "(3, 4)" in str(error.value)


@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("ops_backend", DEVICES, indirect=True)
@pytest.mark.parametrize("return_state,keep", [(False, 1.0), (True, 0.5)])
def test_compute_once(ops_backend, monkeypatch, cls, return_state, keep):
    mixed = backend.get_device() == "gpu"
    if mixed:
        monkeypatch.setattr(amp, "STATE", amp._AmpState())
        backend.set_dtype("float32")
        backend.set_mixed_precision(True)
    calls = Counter()
    original = Parameter.to_compute

    def counted(param):
        calls[id(param)] += 1
        return original(param)

    monkeypatch.setattr(Parameter, "to_compute", counted)
    layer = cls(4, recurrent_keep_prob=keep)
    with amp.autocast() if mixed else nullcontext():
        layer(_random(2, 6, 3), return_state=return_state)
    assert calls == Counter(id(p) for p in layer.parameters())


@pytest.mark.parametrize("cls", LAYERS)
def test_compute_after_adam(lunar, cls):
    from lunarlearn.nn.optim.optimizers.adam import Adam

    layer = cls(4, return_sequences=True)
    layer(_random(2, 6, 3)).sum().backward()
    Adam(learning_rate=0.01).step(layer.parameters())
    # A new batch needs fresh weights, both in the sequence and in a standalone step.
    _check(layer, _random(3, 6, 3))
    _check(layer.cell, _random(3, 3), _state(layer.cell, 3))


# F3.15a-C: an explicit state replaces the stored one, and an interrupted sequence
# must not leave its compute weights to later calls.
@pytest.mark.parametrize("cls", LAYERS)
def test_explicit_state_new_batch(lunar, cls):
    layer = cls(4, return_sequences=True, stateful=True)
    layer(_random(2, 3, 3))
    x, state = _random(3, 5, 3), _state(layer.cell, 3)
    p = {k: to_torch(v) for k, v in layer.cell.named_parameters()}
    initial = tuple(map(to_torch, state)) if isinstance(state, tuple) else to_torch(state)
    expected, _ = _reference(layer.cell, p, to_torch(x), initial)
    assert_close_torch(layer(x, initial_state=state), expected)


@pytest.mark.parametrize("cls", LAYERS)
def test_compute_after_error(lunar, cls, monkeypatch):
    from lunarlearn.nn.optim.optimizers.adam import Adam

    layer = cls(4)
    forward, calls = layer.cell.forward, []

    def failing(*args):
        calls.append(None)
        if len(calls) == 3:
            raise RuntimeError("interrupted step")
        return forward(*args)

    monkeypatch.setattr(layer.cell, "forward", failing)
    with pytest.raises(RuntimeError, match="interrupted step"):
        layer(_random(2, 6, 3))
    monkeypatch.undo()
    out = layer.cell(_random(2, 3), _state(layer.cell, 2))
    sum(t.sum() for t in _tuple(out)).backward()
    Adam(learning_rate=0.01).step(layer.parameters())
    _check(layer.cell, _random(3, 3), _state(layer.cell, 3))


@pytest.mark.parametrize("batch,length", [(2, None), (3, None), (2, 1), (2, 3)])
def test_lstm_requires_pair(lunar, batch, length):
    # A two-row tensor unpacks successfully but its rows are not h and c.
    state = _random(batch, 4) if length is None else tuple(_random(batch, 4) for _ in range(length))
    with pytest.raises(ValueError, match=r"(?i)(?=.*\bLSTM\b)(?=.*\(h,\s*c\))"):
        LSTM(4)(_random(batch, 2, 3), initial_state=state)


@pytest.mark.parametrize("name", ["h", "c"])
def test_lstm_names_bad_state(lunar, name):
    state = tuple(_random(3, 5 if key == name else 4) for key in ("h", "c"))
    with pytest.raises(ValueError, match=rf"\b{name}\b") as error:
        LSTM(4)(_random(3, 2, 3), initial_state=state)
    assert "(3, 5)" in str(error.value) and "(3, 4)" in str(error.value)


@pytest.mark.parametrize("cls", [RNN, GRU])
@pytest.mark.parametrize("batch", [2, 3])
def test_single_tensor_initial_state(lunar, cls, batch):
    _check(cls(4), _random(batch, 2, 3), _random(batch, 4))


@pytest.mark.parametrize("kind,detail", [
    ("tensor", "Tensor of shape (2, 4)"),
    ("tuple", "tuple of length 3"),
    ("list", "list of length 1"),
])
@pytest.mark.xfail(strict=True, reason="K-580")
def test_lstm_received_state(lunar, kind, detail):
    h = _random(2, 4)
    state = {"tensor": h, "tuple": (h, h, h), "list": [h]}[kind]
    with pytest.raises(ValueError) as error:
        LSTM(4)(_random(2, 2, 3), initial_state=state)
    assert detail in str(error.value)
