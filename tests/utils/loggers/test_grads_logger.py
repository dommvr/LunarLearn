"""Check gradient logs against independent NumPy snapshots of SGD steps."""

import csv
import json
import threading

import numpy as np
import pytest

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.utils.loggers import GradsLogger


def _steps():
    layer = Dense(2)
    layer.initialize((3,))
    model = Sequential(layer)
    optimizer = SGD(learning_rate=0.03)
    rng = np.random.default_rng(42)
    layer.b.data[...] = backend.xp.asarray([0.3, -0.5])
    for _ in range(3):
        optimizer.zero_grad(model.parameters())
        x = Tensor(backend.xp.asarray(rng.normal(size=(4, 3)), dtype=backend.DTYPE))
        ops.mean(model(x) ** 2).backward()
        optimizer.step(model.parameters())
        yield model


def _stats(samples, prefix=""):
    gradients = np.concatenate([g.ravel() for g, _ in samples])
    ratios = [np.linalg.norm(g) / (np.linalg.norm(w) + 1e-12) for g, w in samples]
    return {
        prefix + "grad_mean": gradients.mean(),
        prefix + "grad_std": gradients.std(),
        prefix + "grad_norm" if prefix else "total_grad_norm": np.linalg.norm(gradients),
        prefix + "grad/weight": np.mean(ratios),
    }


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("mode", [
    "batch", pytest.param(
        "epoch",
        marks=pytest.mark.xfail(strict=True, reason="K-597"),
    ),
])
def test_gradient_statistics(lunar, request, device, mode):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    logger = GradsLogger(grad_log_mode=mode, grad_log_every=2)
    steps = []
    for batch, model in enumerate(_steps()):
        steps.append([
            tuple(backend.to_device(a, "cpu").astype(np.float64) for a in (p.grad, p.data))
            for p in model.parameters()
        ])
        logger.add(model, epoch=1, batch=batch, n_batches=3)
        if mode == "epoch" and batch < 2:
            assert not logger.records

    records = logger.records["Epoch_1"]
    if mode == "batch":
        assert list(records) == ["batch_0", "batch_2"]
        windows = [(records[f"batch_{i}"], [steps[i]]) for i in (0, 2)]
    else:
        windows = [(records, steps)]
    for actual, window in windows:
        expected = _stats([pair for step in window for pair in step])
        for i, samples in enumerate(zip(*window, strict=True)):
            expected.update(_stats(samples, f"param_{i}_"))
        assert actual == pytest.approx(expected, rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("fmt", ["json", "csv"])
@pytest.mark.parametrize("save", ["manual", "sync", "async"])
def test_gradient_exports(lunar, tmp_path, monkeypatch, fmt, save):
    logger = GradsLogger("batch", autosave=fmt if save != "manual" else None, save_path=tmp_path)
    threads = []
    start = threading.Thread.start

    def track(thread):
        threads.append(thread)
        start(thread)

    model = next(_steps())
    if save == "sync":
        monkeypatch.setattr(logger, "_autosave_async", logger._autosave)
    elif save == "async":
        monkeypatch.setattr(threading.Thread, "start", track)
    logger.add(model, epoch=1, batch=0, n_batches=1)
    path = tmp_path / f"grads_logs.{fmt}"
    if save == "manual":
        getattr(logger, f"to_{fmt}")(path)
    elif save == "async":
        assert threads
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
    if fmt == "json":
        assert json.loads(path.read_text()) == logger.records
    else:
        with path.open(newline="") as stream:
            row, = csv.DictReader(stream)
        assert row.pop("epoch") == "Epoch_1"
        assert row.pop("batch") == "batch_0"
        assert {k: float(v) for k, v in row.items()} == logger.records["Epoch_1"]["batch_0"]
