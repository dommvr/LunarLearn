"""Scheduler discovery and dispatch without a training loop."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lunarlearn.nn import Module, ModuleList, Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.train.scheduler_manager import SchedulerManager


class Network(Module):
    def __init__(self, layer, nested):
        super().__init__()
        self.block = ModuleList([layer]) if nested else layer


@pytest.mark.parametrize("kind", ["sequential", "custom", "nested"])
@pytest.mark.xfail(strict=True, reason="K-279")
def test_no_schedulers(lunar, kind):
    layer = Dense(2)
    layer.initialize((3,))
    model = (
        Sequential(layer) if kind == "sequential" else Network(layer, kind == "nested")
    )
    manager = SchedulerManager(model, SimpleNamespace(scheduler=None))
    manager.auto_register_all()
    manager.step()
    manager.step(epoch=1, batch=2)
    assert manager.schedulers == []


@pytest.mark.parametrize(
    "shared",
    [
        pytest.param(False, marks=pytest.mark.xfail(strict=True, reason="K-279")),
        pytest.param(True, marks=pytest.mark.xfail(strict=True, reason="K-339")),
    ],
)
def test_auto_register_once(lunar, shared):
    layer = Dense(2)
    layer.initialize((3,))
    optimizer = SimpleNamespace()
    layer.optimizer = SimpleNamespace()
    layer.W.optimizer = SimpleNamespace()
    schedulers = [Mock(mode="batch") for _ in range(1 if shared else 5)]
    for i, owner in enumerate(
        [optimizer, layer, layer.W, layer.optimizer, layer.W.optimizer]
    ):
        owner.scheduler = schedulers[0 if shared else i]
    manager = SchedulerManager(Network(layer, True), optimizer)
    manager.auto_register_all()
    assert len(manager.schedulers) == len(schedulers)
    manager.step(batch=7)
    for scheduler in schedulers:
        scheduler.step.assert_called_once_with(7)


def test_manual_optimizer_and_deep_supervision_dispatch():
    manual, opt, head = Mock(mode="epoch"), Mock(mode="batch"), Mock(mode="epoch")
    manager = SchedulerManager(
        optimizer=SimpleNamespace(scheduler=opt),
        deep_supervision=SimpleNamespace(classifiers=[SimpleNamespace(scheduler=head)]),
    )
    manager.register(manual)
    manager.auto_register_all()
    manager.step()
    manager.step(batch=3)
    manual.step.assert_not_called()
    head.step.assert_not_called()
    manager.step(epoch=2)
    opt.step.assert_called_once_with(3)
    manual.step.assert_called_once_with(2)
    head.step.assert_called_once_with(2)
