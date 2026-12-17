"""In-place transfers of model weights, gradients and optimizer state."""

from collections import namedtuple

import numpy as np
import pytest


def test_stateful_validates_device_before_traversal(lunar, monkeypatch):
    from lunarlearn.core.backend import backend
    from lunarlearn.core.stateful import Stateful

    state = Stateful()
    state.values = (np.ones(2),)
    original = state.values
    with pytest.raises(ValueError, match="device"):
        state.to("unknown")
    assert state.values is original

    monkeypatch.setattr(backend, "_CUPY_AVAILABLE", True)
    monkeypatch.setattr(backend, "gpu_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        state.to("gpu")
    assert state.values is original


@pytest.mark.gpu
def test_module_moves_shared_state_and_cycles_without_following_graph(lunar, gpu):
    from lunarlearn.nn.module import Module

    root = Module()
    child = Module()
    parent = lunar.Tensor([1.5, -2.0], requires_grad=True)
    child.output = (parent * 2).retain_grad()
    child.output.backward(np.array([0.75, -0.5]), retain_graph=True)
    child.owner = root
    shared = child.output.data
    items = [child, shared]
    root.cache = (items, {"values": shared, "grad": child.output.grad})
    items.append(root.cache)

    for device, xp in (("cuda", gpu), ("cpu", np)):
        assert root.to(device) is root
        assert root.cache[0] is items
        assert items[0] is child and child.owner is root
        assert items[2] is root.cache
        assert items[1] is root.cache[1]["values"] is child.output.data
        assert root.cache[1]["grad"] is child.output.grad
        assert isinstance(child.output.data, xp.ndarray)
        assert isinstance(child.output.grad, xp.ndarray)
        assert child.output._prev[0] is parent
        assert parent.device == lunar.get_device() == "cpu"
        np.testing.assert_array_equal(child.output.numpy(), [3.0, -4.0])
        xp.testing.assert_array_equal(child.output.grad, xp.asarray([0.75, -0.5]))


@pytest.mark.gpu
def test_stateful_preserves_namedtuple_fields(lunar, gpu):
    from lunarlearn.core.stateful import Stateful

    Cache = namedtuple("Cache", ("data", "grad"))
    state = Stateful()
    state.cache = Cache(np.array([1.0, 2.0]), np.array([-0.5, 0.75]))

    state.to("gpu")

    assert type(state.cache) is Cache
    assert isinstance(state.cache.data, gpu.ndarray)
    assert isinstance(state.cache.grad, gpu.ndarray)
    np.testing.assert_array_equal(state.cache.data.get(), [1.0, 2.0])
    np.testing.assert_array_equal(state.cache.grad.get(), [-0.5, 0.75])


@pytest.mark.gpu
def test_dense_and_adam_resume_on_gpu(lunar, gpu):
    from lunarlearn.nn.layers.dense import Dense
    from lunarlearn.nn.optim.optimizers.adam import Adam

    def initialize():
        layer = Dense(2, activation="tanh", w_init="he", bias=False)
        layer.initialize((3,))
        layer.W.data[...] = [[0.3, -0.5, 0.1], [-0.4, 0.2, 0.7]]
        return layer, Adam(learning_rate=0.01)

    def step(layer, optimizer, batch):
        layer.W.zero_grad()
        prediction = layer(lunar.Tensor(batch))
        (prediction * prediction).mean().backward()
        optimizer.step(layer.parameters())

    first = [[0.1, 0.3, -1.0], [1.5, -0.5, 0.8]]
    second = [[0.9, -1.2, 0.3], [0.2, 0.5, -0.7]]
    reference, cpu_adam = initialize()
    step(reference, cpu_adam, first)
    step(reference, cpu_adam, second)

    layer, adam = initialize()
    step(layer, adam, first)
    weight = layer.W
    before = weight.data.copy()
    grad = weight.grad.copy()
    assert layer.to("gpu") is layer
    assert isinstance(adam.state[weight]["m"], np.ndarray)
    assert adam.to("gpu") is adam
    assert layer.W is weight
    assert weight.master.device == weight.compute.device == "gpu"
    np.testing.assert_array_equal(weight.data.get(), before)
    np.testing.assert_array_equal(weight.grad.get(), grad)
    assert isinstance(adam.learning_rate, gpu.ndarray)
    for moment in ("m", "v"):
        assert isinstance(adam.state[weight][moment], gpu.ndarray)

    lunar.use_gpu(warmup=False)
    step(layer, adam, second)
    assert adam.t == 2
    assert isinstance(weight.grad, gpu.ndarray)
    assert weight.data.dtype == reference.W.data.dtype == np.float64
    assert not np.array_equal(weight.data.get(), before)
    np.testing.assert_allclose(weight.data.get(), reference.W.data, rtol=1e-10, atol=0)

    assert layer.to("cpu") is layer
    assert adam.to("cpu") is adam
    assert weight.master.device == weight.compute.device == "cpu"
    assert isinstance(weight.grad, np.ndarray)
    assert isinstance(adam.learning_rate, np.ndarray)
    np.testing.assert_allclose(weight.data, reference.W.data, rtol=1e-10, atol=0)
    for moment in ("m", "v"):
        actual = adam.state[weight][moment]
        assert isinstance(actual, np.ndarray)
        np.testing.assert_allclose(actual, cpu_adam.state[reference.W][moment], rtol=1e-10, atol=0)
