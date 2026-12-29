"""Bidirectional recurrence against batch-first PyTorch and reset-before GRU equations."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor import RecurrentDropout
from lunarlearn.nn.layers import GRU, LSTM, RNN, GRUCell, RNNCell, RecurrentBase
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.layers.test_recurrent import (
    DEVICES,
    LAYERS,
    _compare_and_backward,
    _gru_step,
    _random,
    _tuple,
)


def _packed(cls, p, bias):
    if cls is RNN:
        groups = [[p[key]] for key in ("Wxh", "Whh", "bxh", "bhh") if key in p]
    elif cls is LSTM:
        groups = [[p[prefix + g] for g in "ifgo"] for prefix in ("W", "U", "b", "ub")
                  if prefix + "i" in p]
    else:
        # torch's update gate keeps the old state. Negating the logits complements z.
        groups = [[p[k + "r"], -p[k + "z"], p[k + "h"]] for k in ("W", "U")]
        if bias:
            # Both candidate biases in reset-before sit outside the reset product.
            groups.extend([
                [p["br_ih"], -p["bz_ih"], p["bh_ih"] + p["bh_hh"]],
                [p["br_hh"], -p["bz_hh"], torch.zeros_like(p["bh_hh"])],
            ])
    return [torch.cat([v.T for v in group]) for group in groups]


def _oracle(cls, params, x, state, bias, dense_gru):
    if dense_gru:
        outputs, finals = [], []
        for i, p in enumerate(params):
            h = state[i] if state is not None else x.new_zeros(len(x), 4)
            steps = []
            for step in (x.flip(1) if i else x).unbind(1):
                h = _gru_step(p, step, h)
                steps.append(h)
            outputs.append(torch.stack(steps[::-1] if i else steps, 1))
            finals.append(h)
        return torch.cat(outputs, -1), torch.stack(finals)

    module = getattr(torch.nn, cls.__name__)(3, 4, bias=bias, batch_first=True,
                                             bidirectional=True, dtype=x.dtype)
    weights = {}
    names = ["weight_ih", "weight_hh"] + (["bias_ih", "bias_hh"] if bias else [])
    for suffix, p in zip(("", "_reverse"), params, strict=True):
        for name, value in zip(names, _packed(cls, p, bias), strict=True):
            weights[name + "_l0" + suffix] = value.flatten() if name.startswith("bias") else value
    return torch.func.functional_call(module, weights, (x, state), strict=True)


def _check_bidirectional(cls, sequences, explicit, dense_gru=False, mixed=False):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    bias = explicit
    layer = cls(4, return_sequences=sequences, bidirectional=True, bias=bias, zero_bias=False)
    layer.initialize((5, 3))
    assert layer.output_shape == ((5, 8) if sequences else (8,))
    cells = (layer.cell, layer.cell_reverse)
    diagonal = cls is GRU and not dense_gru
    if diagonal:
        # A diagonal Uh commutes with the elementwise reset gate.
        for cell in cells:
            cell.Uh.data[...] *= backend.xp.eye(4, dtype=backend.DTYPE)
    params = [{k: to_torch(v, requires_grad=True) for k, v in cell.named_parameters()} for cell in cells]
    assert len(layer.parameters()) == sum(map(len, params))
    x = _random(2, 5, 3)
    initial = [_random(2, 2, 4) for _ in range(2 if cls is LSTM else 1)] if explicit else []
    refs = [to_torch(t, requires_grad=True) for t in (x, *initial)]
    state = (tuple(initial) if cls is LSTM else initial[0]) if explicit else None
    ref_state = (tuple(refs[1:]) if cls is LSTM else refs[1]) if explicit else None
    with amp.autocast() if mixed else nullcontext():
        y, final = layer(x, initial_state=state, return_state=True)
    if mixed:
        assert all(p.compute.dtype == np.float16 for p in layer.parameters())
    expected, end = _oracle(cls, params, refs[0], ref_state, bias, dense_gru)
    if not sequences:
        expected = torch.cat(_tuple(end)[0].unbind(0), -1)
    tol = _compare_and_backward((y, *_tuple(final)), (expected, *_tuple(end)), mixed)
    for value, ref in zip((x, *initial), refs, strict=True):
        assert_close_torch(value.grad, ref.grad, **tol)
    for cell, p in zip(cells, params, strict=True):
        for name, value in cell.named_parameters():
            grad, target = value.grad, p[name].grad
            if diagonal and name == "Uh":
                # Off-diagonal perturbations leave the shared parameter space.
                grad, target = to_torch(grad).diag(), target.diag()
            assert_close_torch(grad, target, **tol)


@pytest.mark.parametrize("ops_backend", DEVICES, indirect=True)
@pytest.mark.parametrize("cls,dense_gru", [(RNN, False), (LSTM, False), (GRU, False), (GRU, True)])
@pytest.mark.parametrize("sequences", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_bidirectional_gradients(ops_backend, cls, sequences, explicit, dense_gru):
    _check_bidirectional(cls, sequences, explicit, dense_gru)


@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("bias,explicit", [(True, False), (False, True)])
def test_bias_independent_of_initial_state(lunar, cls, bias, explicit):
    """Cover the bias and initial state pairs that test_bidirectional_gradients leaves out."""
    layer = cls(4, return_sequences=True, bidirectional=True, bias=bias, zero_bias=False)
    layer.initialize((5, 3))
    cells = (layer.cell, layer.cell_reverse)
    params = [{k: to_torch(v, requires_grad=True) for k, v in cell.named_parameters()} for cell in cells]
    x = _random(2, 5, 3)
    initial = [_random(2, 2, 4) for _ in range(2 if cls is LSTM else 1)] if explicit else []
    refs = [to_torch(t, requires_grad=True) for t in (x, *initial)]
    state = ref_state = None
    if explicit:
        state, ref_state = (tuple(initial), tuple(refs[1:])) if cls is LSTM else (initial[0], refs[1])
    y, final = layer(x, initial_state=state, return_state=True)
    expected, end = _oracle(cls, params, refs[0], ref_state, bias, dense_gru=cls is GRU)
    _compare_and_backward((y, *_tuple(final)), (expected, *_tuple(end)), mixed=False)
    for value, ref in zip((x, *initial), refs, strict=True):
        assert_close_torch(value.grad, ref.grad)
    for cell, p in zip(cells, params, strict=True):
        assert any(name.startswith(("b", "ub")) for name in p) == bias
        for name, value in cell.named_parameters():
            assert_close_torch(value.grad, p[name].grad)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_bidirectional_amp(ops_backend, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    _check_bidirectional(LSTM, True, True, mixed=True)


@pytest.mark.parametrize("cls", LAYERS)
def test_bidirectional_restore(lunar, cls, tmp_path):
    layer = cls(4, bidirectional=True)
    x = _random(3, 4, 3)
    expected = layer(x)
    path = tmp_path / "model.npz"
    lunarlearn.save(layer, path)
    state = lunarlearn.load(path)
    clone = cls(4, bidirectional=True)
    assert clone.load_state_dict(state) == ([], [])
    assert_close_torch(clone(x), expected)
    single = cls(4)
    single(x)
    with pytest.raises(KeyError, match="cell_reverse"):
        single.load_state_dict(state)
    with pytest.raises(KeyError, match="cell_reverse"):
        clone.load_state_dict(single.state_dict())
    missing, extra = single.load_state_dict(state, strict=False)
    assert not missing and extra
    assert_close_torch(single(x), expected[:, :4])


@pytest.mark.parametrize("cls", LAYERS)
def test_bidirectional_state_validation(lunar, cls):
    with pytest.raises(ValueError, match="stateful"):
        cls(4, stateful=True, bidirectional=True)
    layer = cls(4, bidirectional=True)
    bad = _random(3, 4)
    with pytest.raises(ValueError, match=r"\(2, 3, 4\)"):
        layer(_random(3, 5, 3), initial_state=(_random(2, 3, 4), bad) if cls is LSTM else bad)


def test_reverse_cell_contract(lunar):
    cell = RNNCell(4)
    for invalid in (cell, GRUCell(4), RNNCell(3)):
        with pytest.raises(ValueError, match="cell_reverse"):
            RecurrentBase(cell, 4, cell_reverse=invalid)


@pytest.mark.parametrize("cls", LAYERS)
def test_reverse_cell_options(lunar, cls):
    """Both directions receive every cell option, not only the shared defaults (F8.2-C)."""
    options = {
        RNN: dict(activation="relu", bias=False),
        LSTM: dict(forget_bias=0.3),
        GRU: dict(activation="sigmoid", bias=False),
    }[cls]
    layer = cls(4, return_sequences=True, bidirectional=True, **options)
    layer.initialize((5, 3))
    cells = (layer.cell, layer.cell_reverse)
    if cls is LSTM:
        # zero_bias=True leaves only the forget offset, split across both biases.
        for cell in cells:
            assert_close_torch(cell.bf.data + cell.ubf.data, torch.full((1, 4), 0.3, dtype=torch.float64))
        return
    x = _random(2, 5, 3)
    expected = []
    for cell, sequence in zip(cells, (to_torch(x), to_torch(x).flip(1)), strict=True):
        p = {k: to_torch(v) for k, v in cell.named_parameters()}
        # The activation comes from the constructor arguments, not from the cell under test.
        h = sequence.new_zeros(2, 4)
        states = []
        for step in sequence.unbind(1):
            if cls is RNN:
                h = torch.relu(step @ p["Wxh"] + h @ p["Whh"])
            else:
                h = _gru_step(p, step, h, activation=torch.sigmoid)
            states.append(h)
        steps = torch.stack(states, 1)
        expected.append(steps if cell is layer.cell else steps.flip(1))
    assert_close_torch(layer(x), torch.cat(expected, -1))


def test_direction_masks(lunar, monkeypatch):
    masks = []
    call = RecurrentDropout.__call__

    def observe(drop, h):
        masks.append(drop.mask.data.copy())
        return call(drop, h)

    monkeypatch.setattr(RecurrentDropout, "__call__", observe)
    layer = LSTM(16, bidirectional=True, recurrent_keep_prob=0.5)
    x = _random(4, 5, 3)
    layer(x)
    assert len(masks) == 10
    for block in (masks[:5], masks[5:]):
        assert set(np.unique(block[0])) == {0, 1}
        for mask in block[1:]:
            np.testing.assert_array_equal(mask, block[0])
    assert not np.array_equal(masks[0], masks[5])
    monkeypatch.undo()
    layer.eval()
    expected = layer(x)
    layer.recurrent_keep_prob = 1.0
    assert_close_torch(layer(x), expected)


@pytest.mark.slow
def test_train_first_symbol(lunar):
    from lunarlearn.data.dataloader.dataloader import DataLoader
    from lunarlearn.data.dataloader.datasets import ArrayDataset
    from lunarlearn.nn.container import Sequential
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.loss import CrossEntropy
    from lunarlearn.nn.optim.optimizers import Adam
    from lunarlearn.train import Trainer

    # Seeds 17, 23 and 41 each classified all 64 held-out examples correctly.
    backend.set_seed(17)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 6, 2))
    labels = np.arange(len(x)) % 2
    x[:, 0, 0] = 2 * labels - 1
    layer = RNN(6, bidirectional=True)
    # With no recurrent path, only the reverse final state sees the first symbol.
    for cell in (layer.cell, layer.cell_reverse):
        cell.set_param("Whh", frozen=True)
    layer.initialize((6, 2))
    for cell in (layer.cell, layer.cell_reverse):
        cell.Whh.data.fill(0)
    model = Sequential(layer, Dense(2))
    trainer = Trainer(model, Adam(learning_rate=0.05), CrossEntropy())
    loader = DataLoader(ArrayDataset(x[:64], labels[:64]), batch_size=64, shuffle=False)
    trainer.train(loader, epochs=20)
    model.eval()
    for cell in (layer.cell, layer.cell_reverse):
        assert not cell.Whh.data.any()
    predictions = model(Tensor(x[64:])).data.argmax(axis=1)
    assert np.mean(predictions == labels[64:]) >= 0.95
