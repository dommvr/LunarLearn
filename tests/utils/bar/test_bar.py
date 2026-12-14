"""Epoch timing and metric reductions, independent of console formatting."""

import time

import numpy as np
import pytest

from lunarlearn.utils.bar import bar


@pytest.mark.parametrize("total", [1, None])
@pytest.mark.xfail(strict=True, reason="K-290")
def test_first_update_same_tick(monkeypatch, total):
    monkeypatch.setattr(time, "time", lambda: 10.0)
    monkeypatch.setattr(time, "perf_counter", lambda: 10.0)
    progress = bar(total, epoch=0, epochs=1)
    progress.update(0, acc=0.25, loss=2.0)
    progress.finish(None, None)
    assert progress.epoch_avg_acc == 0.25
    assert progress.epoch_avg_loss == 2.0


@pytest.mark.parametrize(
    "total",
    [3, pytest.param(None, marks=pytest.mark.xfail(strict=True, reason="K-290"))],
)
def test_epoch_means(monkeypatch, total):
    now = 0.0
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(time, "perf_counter", lambda: now)
    progress = bar(total, epoch=1, epochs=2)
    for i, (acc, loss) in enumerate([(0.25, 3), (0.5, 1), (0.75, 2)]):
        now += 1
        progress.update(i, np.float32(acc), np.float64(loss))
    progress.finish(np.float32(0.9), np.float64(0.1))
    assert progress.epoch_avg_acc == pytest.approx(0.5)
    assert progress.epoch_avg_loss == pytest.approx(2.0)
