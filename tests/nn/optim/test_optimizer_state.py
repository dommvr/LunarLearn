"""Named optimizer checkpoints, including continuation on new parameters (K-272)."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import (
    AdaBound, AdaDelta, AdaFactor, AdaGrad, Adam, AdamW, Adan, AdaNorm, LAMB,
    Lion, Muon, Nadam, QHAdam, QHAdamW, RAdam, RAdamW, Ranger, Ranger21, RMSProp,
    SGD, SGDMomentum, Shampoo, Sophia,
)
from lunarlearn.nn.optim.schedulers import CosineAnnealing, OneCycleLR, ReduceLROnPlateau
from tests.helpers import assert_close_torch, to_torch


_CASES = [
    pytest.param(cls, {}, id=cls.__name__)
    for cls in (
        AdaBound, AdaDelta, AdaFactor, AdaGrad, Adam, Adan, AdaNorm, LAMB, Lion,
        Muon, Nadam, QHAdam, QHAdamW, RAdam, RAdamW, RMSProp, SGD, SGDMomentum,
    )
] + [
    pytest.param(AdamW, {"weight_decay": 0.2}, id="AdamW"),
    pytest.param(Ranger, {"k": 3}, id="Ranger"),
    pytest.param(Ranger21, {"k": 3, "use_ema": True}, id="Ranger21-ema"),
    pytest.param(Ranger21, {"k": 3, "use_ema": False}, id="Ranger21"),
    pytest.param(Shampoo, {"update_freq": 2, "graft": "sgd", "epsilon": 0.02}, id="Shampoo-sgd"),
    pytest.param(Shampoo, {"update_freq": 2, "graft": "adam", "epsilon": 0.02}, id="Shampoo-adam"),
    pytest.param(Sophia, {"mode": "G"}, id="Sophia-G"),
    pytest.param(Sophia, {"mode": "H"}, id="Sophia-H"),
]

_X = [[0.5, 0.25], [-0.75, 0.5], [1., -0.5], [-0.25, -1.]]
_Y = [[0.3, -0.1], [0.2, 0.4], [-0.8, 0.1], [0.5, -0.7]]


def _model(seed=42):
    backend.set_seed(seed)
    model = Sequential(Dense(3), Dense(2))
    model(Tensor(_X))
    return model


def _train(model, optimizer, steps):
    x, y = Tensor(_X), Tensor(_Y)
    params = model.parameters(with_layer=True)
    for _ in range(steps):
        optimizer.zero_grad(params)
        ((model(x) - y) ** 2).mean().backward()
        optimizer.step(params)


def _assert_tree(actual, expected, *, exact=True):
    """Compare every buffer, including scalar estimates and Shampoo matrix lists."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree(actual[key], expected[key], exact=exact)
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        for a, b in zip(actual, expected, strict=True):
            _assert_tree(a, b, exact=exact)
    elif backend.is_array(expected) or isinstance(expected, np.generic):
        assert backend.device_of(actual) == backend.get_device()
        assert actual.dtype == expected.dtype
        if exact:
            np.testing.assert_array_equal(actual, expected)
        else:
            assert_close_torch(actual, expected)
    else:
        assert actual == expected


def _to_cpu(value, gpu):
    if isinstance(value, dict):
        return {key: _to_cpu(item, gpu) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item, gpu) for item in value]
    return gpu.asnumpy(value) if isinstance(value, gpu.ndarray) else value


def _resume(factory, kwargs, *, gpu=None, to_cpu=False):
    reference, uninterrupted = _model(), factory(**kwargs)
    _train(reference, uninterrupted, 6)
    model, optimizer = _model(), factory(**kwargs)
    _train(model, optimizer, 3)
    weights, saved = model.state_dict(), optimizer.state_dict(model)
    assert saved["_type"] == factory.__name__
    if factory is SGD:
        assert "state" not in saved
    else:
        assert saved["state"].keys() == dict(model.named_parameters()).keys()

    if to_cpu:
        weights, saved = _to_cpu(weights, gpu), _to_cpu(saved, gpu)
        backend.use_cpu()
    restored, resumed = _model(seed=171), factory(**kwargs)
    restored.load_state_dict(weights)
    resumed.load_state_dict(saved, restored)
    if factory in (Ranger, Ranger21):
        assert resumed.step_counter == 3
    _assert_tree(resumed.state_dict(restored), saved, exact=gpu is None)
    _train(restored, resumed, 3)
    for name, param in restored.named_parameters():
        _assert_tree(param.data, dict(reference.named_parameters())[name].data, exact=gpu is None)
    _assert_tree(resumed.state_dict(restored), uninterrupted.state_dict(reference), exact=gpu is None)


@pytest.mark.parametrize("factory,kwargs", _CASES)
def test_resume_matches_uninterrupted(lunar, factory, kwargs):
    _resume(factory, kwargs)


@pytest.mark.gpu
@pytest.mark.parametrize("to_cpu", [False, True], ids=["gpu", "cpu"])
@pytest.mark.parametrize("factory,kwargs", _CASES)
def test_resume_from_gpu(lunar, gpu, factory, kwargs, to_cpu):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    _resume(factory, kwargs, gpu=gpu, to_cpu=to_cpu)


@pytest.mark.gpu
def test_load_moves_buffers_to_parameter_device(lunar, gpu):
    model, optimizer = _model(), Shampoo()
    _train(model, optimizer, 1)
    saved = optimizer.state_dict(model)
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    target, resumed = _model(), Shampoo()
    resumed.load_state_dict(saved, target)
    assert isinstance(resumed.learning_rate, gpu.ndarray)
    assert resumed.learning_rate.dtype == np.float32
    for name, p in target.named_parameters():
        buffers = resumed.state[p]
        assert isinstance(buffers["m"], gpu.ndarray)
        assert buffers["m"].dtype == np.float32
        assert_close_torch(buffers["m"], saved["state"][name]["m"])
        for matrix in buffers["preconds"] + buffers["invs"]:
            assert isinstance(matrix, gpu.ndarray)
            assert matrix.dtype == np.float32


def test_snapshot_and_loaded_arrays_are_independent(lunar):
    model, optimizer = _model(), Shampoo()
    _train(model, optimizer, 2)
    saved = optimizer.state_dict(model)
    before = deepcopy(saved)
    restored = Shampoo()
    restored.load_state_dict(saved, model)
    p = model.get_submodule("0").W
    for opt in (optimizer, restored):
        opt.learning_rate[...] = 7
        opt.state[p]["m"][...] = 8
        opt.state[p]["preconds"][0][...] = 9
        _assert_tree(saved, before)


def test_adabound_uses_original_rate_after_schedule(lunar):
    model, optimizer = _model(), AdaBound(learning_rate=0.07, gamma=3.)
    _train(model, optimizer, 2)
    optimizer.learning_rate[...] = 0.02
    target, resumed = _model(seed=85), AdaBound(learning_rate=0.4, gamma=3.)
    target.load_state_dict(model.state_dict())
    resumed.load_state_dict(optimizer.state_dict(model), target)
    assert resumed.initial_lr == 0.07
    assert resumed.learning_rate == 0.02
    _train(model, optimizer, 1)
    _train(target, resumed, 1)
    for p, q in zip(target.parameters(), model.parameters(), strict=True):
        np.testing.assert_array_equal(p.data, q.data)


@pytest.mark.parametrize("factory,torch_factory,options", [
    pytest.param(Adam, torch.optim.Adam, {}, id="Adam"),
    # LunarLearn's moving average is (1 - beta) times the torch momentum buffer.
    pytest.param(SGDMomentum, torch.optim.SGD, {"lr": 0.01 * (1 - 0.9), "momentum": 0.9}, id="momentum"),
])
def test_resume_matches_torch(lunar, factory, torch_factory, options):
    model, optimizer = _model(), factory()
    params = [to_torch(p.data, requires_grad=True) for p in model.parameters()]
    reference = torch_factory(params, **options)
    x, y = (torch.tensor(data, dtype=torch.float64) for data in (_X, _Y))
    for step in range(6):
        if step == 3:
            target, resumed = _model(seed=87), factory()
            target.load_state_dict(model.state_dict())
            resumed.load_state_dict(optimizer.state_dict(model), target)
            model, optimizer = target, resumed
            params = [p.detach().clone().requires_grad_() for p in params]
            fresh = torch_factory(params, **options)
            fresh.load_state_dict(reference.state_dict())
            reference = fresh

        _train(model, optimizer, 1)
        reference.zero_grad()
        w0, b0, w1, b1 = params
        prediction = (x @ w0.T + b0) @ w1.T + b1
        ((prediction - y) ** 2).mean().backward()
        reference.step()
        for p, q in zip(model.parameters(), params, strict=True):
            assert_close_torch(p.data, q)


def test_load_replaces_only_the_supplied_scope(lunar):
    model, optimizer = _model(), Adam()
    _train(model, optimizer, 2)
    saved = optimizer.state_dict(model)
    first, second = model.get_submodule("0"), model.get_submodule("1")
    first.trainable = False
    _assert_tree(optimizer.state_dict(model), saved)
    other = deepcopy(optimizer.state[second.W])
    local = optimizer.state_dict(model)
    del local["state"]["0.b"], local["learning_rate"]
    local["state"]["0.W"]["m"][...] = 11
    optimizer.learning_rate[...] = 0.2
    optimizer.load_state_dict(local, model)
    assert first.b not in optimizer.state
    np.testing.assert_array_equal(optimizer.state[first.W]["m"], 11)
    assert optimizer.learning_rate == 0.2
    optimizer.load_state_dict(Adam().state_dict(), first)
    assert first.W not in optimizer.state
    _assert_tree(optimizer.state[second.W], other)


def test_nonempty_state_requires_matching_model(lunar):
    model, optimizer = _model(), Adam()
    _train(model, optimizer, 1)
    saved = optimizer.state_dict(model)
    with pytest.raises(ValueError, match=r"state_dict\(model\)"):
        optimizer.state_dict()
    with pytest.raises(ValueError, match="model"):
        Adam().load_state_dict(saved)
    with pytest.raises(ValueError) as error:
        optimizer.state_dict(model.get_submodule("0"))
    for part in ("2 parameter", "(2, 3)", "(1, 2)"):
        assert part in str(error.value)
    with pytest.raises(KeyError) as error:
        Adam().load_state_dict(saved, Sequential(Dense(3), Dense(2)))
    for part in ("forward", "state.0.W", "state.0.b", "state.1.W", "state.1.b"):
        assert part in str(error.value)


@pytest.mark.parametrize("field,value,error", [
    ("_type", "AdamW", ValueError),
    ("surprise", 1, KeyError),
    ("learning_rate", "x", ValueError),
    ("learning_rate", np.ones(1), ValueError),
    ("enable_weight_decay", 1, ValueError),
    ("t", 2.5, ValueError),
    ("state", None, KeyError),
    ("state", [], ValueError),
    ("state.unknown", {}, KeyError),
    ("state.1.b.m", np.zeros((2,)), ValueError),
    ("state.1.b.m", np.zeros((1, 2), dtype=complex), ValueError),
    ("state.1.b.v", None, ValueError),
    ("state.1.b.extra", 1, ValueError),
    ("state.1.b.step", True, ValueError),
])
def test_invalid_state_is_atomic(lunar, field, value, error):
    model, optimizer = _model(), Adam()
    _train(model, optimizer, 2)
    before = optimizer.state_dict(model)
    weights = model.state_dict()
    saved = deepcopy(before)
    # A premature write would change both a setting and an earlier parameter.
    saved["learning_rate"] = 0.5
    saved["state"]["0.W"]["m"][...] = 17
    if field.startswith("state.1.b."):
        parent, key = saved["state"]["1.b"], field.split(".")[-1]
    elif field == "state.unknown":
        parent, key = saved["state"], "unknown"
    else:
        parent, key = saved, field
    if value is None:
        del parent[key]
    else:
        parent[key] = value
    with pytest.raises(error) as caught:
        optimizer.load_state_dict(saved, model)
    message = str(caught.value)
    assert field in message
    if field == "state.unknown":
        assert "forward" in message
    if field == "state.1.b.m" and value.shape == (2,):
        assert "(1, 2)" in message and "(2,)" in message
    _assert_tree(optimizer.state_dict(model), before)
    np.testing.assert_equal(model.state_dict(), weights)


@pytest.mark.parametrize("factory,key,bad", [
    (Shampoo, "preconds", [np.eye(3)]),
    (Shampoo, "invs", [np.eye(3), np.eye(1)]),
    (AdaFactor, "row_avg", np.zeros((3, 2))),
    (Sophia, "h", np.zeros(())),
    (lambda: Ranger21(use_ema=False), "ema", np.zeros((3, 2))),
])
def test_invalid_structured_buffer(lunar, factory, key, bad):
    model, optimizer = _model(), factory()
    _train(model, optimizer, 1)
    saved = optimizer.state_dict(model)
    saved["state"]["0.W"][key] = bad
    target = factory()
    with pytest.raises(ValueError) as error:
        target.load_state_dict(saved, model)
    assert f"state.0.W.{key}" in str(error.value)
    assert not target.state


# Review F4.3-C (D-076). With k=3 the save after 3 steps falls on a Lookahead sync, where
# the slow weights equal the fast ones, so restoring them from the model went unnoticed.
@pytest.mark.parametrize("factory,kwargs", [
    pytest.param(Ranger, {"k": 2}, id="Ranger"),
    pytest.param(Ranger21, {"k": 2, "use_ema": True}, id="Ranger21-ema"),
    pytest.param(Ranger21, {"k": 2, "use_ema": False}, id="Ranger21"),
])
def test_resume_between_lookahead_syncs(lunar, factory, kwargs):
    model, optimizer = _model(), factory(**kwargs)
    _train(model, optimizer, 3)
    # Synced at step 2, so after step 3 every slow copy lags its parameter.
    for p in model.parameters():
        assert not np.array_equal(optimizer.state[p]["slow"], p.data)
    _resume(factory, kwargs)


_METRICS = [1.0, 0.9, 0.95, 0.97, 0.96, 0.99]


@pytest.mark.parametrize("make", [
    pytest.param(lambda opt: CosineAnnealing(opt, "learning_rate", max_epochs=4), id="epoch"),
    # OneCycleLR also drives beta1, which the snapshot leaves to the scheduler.
    pytest.param(lambda opt: OneCycleLR(opt, "learning_rate", max_value=0.05, total_steps=8), id="step"),
    # The plateau counters after step 3 decide both later reductions.
    pytest.param(lambda opt: ReduceLROnPlateau(opt, "learning_rate", factor=0.5, patience=1), id="metric"),
])
def test_resume_with_attached_scheduler(lunar, make):
    def run(model, optimizer, start, steps):
        x, y = Tensor(_X), Tensor(_Y)
        params = model.parameters(with_layer=True)
        scheduler = optimizer.scheduler
        for index in range(start, start + steps):
            # Trainer steps index schedulers before the update and metric ones after it.
            if not getattr(scheduler, "requires_metric", False):
                scheduler.step(index)
            optimizer.zero_grad(params)
            ((model(x) - y) ** 2).mean().backward()
            optimizer.step(params)
            if getattr(scheduler, "requires_metric", False):
                scheduler.step(_METRICS[index])

    def build(seed, learning_rate=1e-3):
        model, optimizer = _model(seed), Adam(learning_rate=learning_rate)
        optimizer.scheduler = make(optimizer)
        return model, optimizer

    reference, uninterrupted = build(42)
    run(reference, uninterrupted, 0, 6)
    model, optimizer = build(42)
    run(model, optimizer, 0, 3)
    weights, saved = model.state_dict(), optimizer.state_dict(model)
    assert "scheduler" in saved

    # A different constructor rate shows that the scheduler's base value comes from the file.
    restored, resumed = build(171, learning_rate=0.3)
    restored.load_state_dict(weights)
    resumed.load_state_dict(saved, restored)
    run(restored, resumed, 3, 3)
    for name, param in restored.named_parameters():
        _assert_tree(param.data, dict(reference.named_parameters())[name].data)
    _assert_tree(resumed.state_dict(restored), uninterrupted.state_dict(reference))
