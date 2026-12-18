"""ConvLSTM against a differentiable i, f, o, g convolution in PyTorch."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import ConvLSTM, ConvLSTMCell
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.layers.test_recurrent import (
    DEVICES, _check_cache, _check_sequence_mask, _compare_and_backward, _random, _tuple,
)


def _reference(x, weight, bias, state=None):
    if state is None:
        h = c = x.new_zeros(len(x), 2, *x.shape[-2:])
    else:
        h, c = state
    outputs = []
    for frame in x.unbind(1):
        gates = F.conv2d(torch.cat((frame, h), dim=1), weight[0], bias, padding=1)
        i, f, o, g = gates.chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        outputs.append(h)
    return torch.stack(outputs, dim=1), (h, c)


def _check(layer, n, t, height, width, mixed=False):
    cell = isinstance(layer, ConvLSTMCell)
    conv = (layer if cell else layer.cell).gate_conv
    x = _random(n, 3, height, width) if cell else _random(n, t, 3, height, width)
    states = [_random(n, 2, height, width) for _ in range(2)] if cell and n > 1 else []
    layer.zero_grad()
    with amp.autocast() if mixed else nullcontext():
        actual = layer(x, *states)
    if mixed:
        assert all(param.compute.dtype == np.float16 for param in layer.parameters())
    inputs = [x, *states]
    refs = [to_torch(a, requires_grad=True) for a in inputs]
    params = [conv.W, conv.b] if layer.bias else [conv.W]
    assert len(layer.parameters()) == len(params)
    weights = [to_torch(a, requires_grad=True) for a in params]
    bias = weights[1].flatten() if layer.bias else None
    sequence, final = _reference(refs[0][:, None] if cell else refs[0], weights[0], bias, refs[1:] or None)
    expected = final if cell else (sequence if layer.return_sequences else sequence[:, -1])
    tol = _compare_and_backward(actual, expected, mixed)
    for a, ref in zip(inputs + params, refs + weights, strict=True):
        assert isinstance(a.data, backend.xp.ndarray) and a.data.dtype == backend.DTYPE
        assert_close_torch(a.grad, ref.grad, **tol)


@pytest.mark.parametrize("cls,options", [
    (ConvLSTMCell, {}), (ConvLSTMCell, dict(bias=False, kernel_size=(3, 3), padding=1)),
    (ConvLSTM, {}), (ConvLSTM, dict(return_sequences=True, bias=False)),
])
@pytest.mark.parametrize("ops_backend", DEVICES, indirect=True)
def test_convolution(ops_backend, cls, options):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    layer = cls(2, **options)
    _check(layer, 2, 6, 4, 5)
    _check(layer, 1, 1, 3, 6)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("cls", [ConvLSTM, ConvLSTMCell])
def test_conv_autocast(ops_backend, cls, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    _check(cls(2), 2, 3, 4, 5, mixed=True)


@pytest.mark.parametrize("cls", [ConvLSTM, ConvLSTMCell])
def test_conv_restore(lunar, cls):
    layer = cls(2)
    conv = (layer.cell if cls is ConvLSTM else layer).gate_conv
    conv.set_param("W", frozen=True, lr_scale=0.25)
    conv.set_param("b", decay_exempt=True)
    x = _random(2, 3, 4, 5) if cls is ConvLSTMCell else _random(2, 3, 3, 4, 5)
    expected = layer(x)
    assert conv.W.frozen and conv.W.lr_scale == 0.25 and conv.b.decay_exempt
    clone = cls(2)
    clone.load_state_dict(layer.state_dict())
    for y, target in zip(_tuple(clone(x)), _tuple(expected), strict=True):
        assert_close_torch(y, target)


@pytest.mark.parametrize("snapshot", [True, False])
def test_conv_batch_lifetime(lunar, snapshot, monkeypatch):
    _check_cache(ConvLSTM(2), _random(2, 3, 3, 4, 5), snapshot, monkeypatch)


def test_conv_stateful(lunar):
    layer = ConvLSTM(2, return_sequences=True, stateful=True)
    x = _random(2, 6, 3, 4, 5)
    first = layer(x[:, :2])
    conv = layer.cell.gate_conv
    expected, _ = _reference(to_torch(x), to_torch(conv.W), to_torch(conv.b).flatten())
    assert_close_torch(first, expected[:, :2])
    assert_close_torch(layer(x[:, 2:]), expected[:, 2:])
    layer.reset_state()
    assert_close_torch(layer(x), expected)
    layer.reset_state(2, (4, 5), np.float64)
    assert_close_torch(layer(x), expected)


def test_conv_sequence_mask(lunar, monkeypatch):
    layer = ConvLSTM(2, recurrent_keep_prob=0.5)
    _check_sequence_mask(layer, _random(2, 6, 3, 4, 5), monkeypatch)


# F3.15N-C: evaluation mode and the batch boundary of the stored state.
def test_conv_eval_disables_dropout(lunar):
    layer = ConvLSTM(2, return_sequences=True, recurrent_keep_prob=0.5)
    layer.eval()
    x = _random(2, 4, 3, 4, 5)
    y = layer(x)
    conv = layer.cell.gate_conv
    expected, _ = _reference(to_torch(x), to_torch(conv.W), to_torch(conv.b).flatten())
    assert_close_torch(y, expected)


def test_conv_stateful_truncates_graph(lunar):
    layer = ConvLSTM(2, return_sequences=True, stateful=True)
    first, second = _random(2, 2, 3, 4, 5), _random(2, 3, 3, 4, 5)
    layer(first)
    stored = to_torch(layer.h_state), to_torch(layer.c_state)
    conv = layer.cell.gate_conv
    ref = to_torch(second, requires_grad=True)
    weights = [to_torch(a, requires_grad=True) for a in (conv.W, conv.b)]
    expected, _ = _reference(ref, weights[0], weights[1].flatten(), stored)
    _compare_and_backward(layer(second), expected, False)
    # Only the second batch receives gradient; the stored maps are constants.
    assert first.grad is None
    for a, b in zip((second, conv.W, conv.b), (ref, *weights), strict=True):
        assert_close_torch(a.grad, b.grad)
