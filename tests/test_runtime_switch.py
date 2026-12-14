"""Exercise runtime device and precision changes with an already imported model."""

import numpy as np
import pytest

from tests.helpers import assert_close_torch, to_torch


def test_new_weights_and_noise_follow_runtime_precision(lunar, monkeypatch):
    from lunarlearn.amp import amp
    from lunarlearn.core.backend import backend
    from lunarlearn.nn.gans.utils import sample_noise
    from lunarlearn.nn.layers.dense import Dense

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    monkeypatch.setattr(amp._AmpState, "available", property(lambda self: backend.MIXED_PRECISION))
    for dtype in (np.float32, np.float64):
        lunar.set_dtype(dtype.__name__)
        layer = Dense(2, activation="tanh", w_init="he", bias=False)
        layer.initialize((3,))
        for mixed in (False, True, False):
            lunar.set_mixed_precision(mixed)
            assert layer.W.master.dtype == dtype
            with amp.autocast():
                assert layer.W.to_compute().dtype == (np.float16 if mixed else dtype)
            assert sample_noise(2, 3).dtype == dtype


@pytest.mark.gpu
def test_dense_sgd_after_gpu_switch(lunar, gpu):
    import torch

    from lunarlearn.nn.layers.dense import Dense
    from lunarlearn.nn.optim.optimizers.sgd import SGD

    batch = np.array([[0.1, 0.3, -1.0], [1.5, -0.5, 0.8]], dtype=np.float32)
    lr = 0.05

    def step(layer, xp):
        optimizer = SGD(learning_rate=lr)
        prediction = layer(lunar.Tensor(batch))
        (prediction * prediction).mean().backward()
        optimizer.step(layer.parameters())
        for array in (optimizer.learning_rate, prediction.data, layer.W.grad, layer.W.data):
            assert isinstance(array, xp.ndarray)
            assert array.dtype == np.float32
        return prediction, layer.W.grad, layer.W.data

    lunar.set_dtype("float32")
    lunar.use_gpu(warmup=False)
    model = Dense(2, activation="tanh", w_init="he", bias=False)
    model.initialize((3,))
    assert isinstance(model.W.data, gpu.ndarray)
    initial = model.W.data.get()
    gpu_result = step(model, gpu)
    assert not np.array_equal(model.W.data.get(), initial)

    # Reuse the exact weights because NumPy and CuPy draw different random sequences.
    lunar.use_cpu()
    reference = Dense(2, activation="tanh", w_init="he", bias=False)
    reference.initialize((3,))
    reference.W.data[...] = initial
    cpu_result = step(reference, np)

    weights = to_torch(initial, requires_grad=True)
    prediction = torch.tanh(to_torch(batch) @ weights.T)
    prediction.square().mean().backward()
    expected = (prediction, weights.grad, weights.detach() - lr * weights.grad)
    for actual, cpu, oracle in zip(gpu_result, cpu_result, expected, strict=True):
        assert_close_torch(actual, cpu, rtol=1e-4)
        assert_close_torch(cpu, oracle, rtol=1e-4)
