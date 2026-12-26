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
        pytest.param(False),
        pytest.param(True),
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


@pytest.mark.parametrize("mode", [
    pytest.param("step"), "batch",
])
def test_optimizer_step_dispatch(mode):
    manager = SchedulerManager()
    scheduler = SimpleNamespace(mode=mode, step=Mock())
    manager.register(scheduler)
    manager.step(epoch=0)
    scheduler.step.assert_not_called()
    manager.step(batch=0)
    manager.step(batch=4)
    assert [call.args for call in scheduler.step.call_args_list] == [(0,), (4,)]


@pytest.mark.parametrize("order", ["before", "after"])
def test_register_and_discovery_keep_one_entry(order):
    first, second = Mock(mode="epoch"), Mock(mode="epoch")
    manager = SchedulerManager(optimizer=SimpleNamespace(scheduler=first))
    actions = [lambda: manager.register(first), manager.auto_register_all]
    for action in actions if order == "before" else actions[::-1]:
        action()
    manager.register(second)
    manager.register(second)
    manager.register(None)
    assert manager.schedulers == [first, second]
    manager.step(epoch=3)
    first.step.assert_called_once_with(3)
    second.step.assert_called_once_with(3)


@pytest.mark.xfail(strict=True, reason="K-696")
def test_head_without_modules_is_skipped(lunar):
    """Its classifier and the heads after it still have their schedulers collected."""
    layer = Dense(2)
    layer.initialize((3,))
    layer.scheduler, own = Mock(mode="epoch"), Mock(mode="epoch")
    classifiers = [SimpleNamespace(scheduler=own, head=lambda x: x), SimpleNamespace(scheduler=None, head=layer)]
    manager = SchedulerManager(deep_supervision=SimpleNamespace(classifiers=classifiers))
    manager.auto_register_all()
    assert manager.schedulers == [own, layer.scheduler]
