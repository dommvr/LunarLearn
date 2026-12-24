"""Scheduler continuation, validation and cross-device checkpoints (K-595, K-599)."""

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import Dropout
from lunarlearn.nn.optim import schedulers as s
from lunarlearn.nn.optim.optimizers import Adam
from tests.nn.optim.test_optimizer_state import _assert_tree, _model, _to_cpu, _train
from tests.nn.optim.test_schedulers import BASE, CASES, _run


@pytest.mark.parametrize("cls,kwargs,oracle,n", CASES)
def test_scheduler_resume(lunar, cls, kwargs, oracle, n):
    original = cls(Adam(learning_rate=BASE), "learning_rate", **kwargs)
    _run(original, range(3))
    resumed = cls(Adam(learning_rate=BASE), "learning_rate", **kwargs)
    resumed.load_state_dict(original.state_dict())
    assert _run(resumed, range(3, n)) == _run(original, range(3, n))
    np.testing.assert_equal(resumed.state_dict(), original.state_dict())


@pytest.mark.parametrize("cls,kwargs,oracle,n", CASES)
def test_scheduler_validation(lunar, cls, kwargs, oracle, n):
    scheduler = cls(Adam(learning_rate=BASE), "learning_rate", **kwargs)
    _run(scheduler, range(2))
    before = scheduler.state_dict()
    rate = scheduler.get_value().copy()
    for key, value, error in [
        ("extra", 1, KeyError), ("_type", "Other", ValueError),
        ("epoch", "text", ValueError), ("initial_value", np.ones(2), ValueError),
        ("last_step", None, KeyError),
    ]:
        state = scheduler.state_dict()
        state["epoch"] = 99
        if value is None:
            del state[key]
        else:
            state[key] = value
        with pytest.raises(error, match=key):
            scheduler.load_state_dict(state)
        np.testing.assert_equal(scheduler.state_dict(), before)
        np.testing.assert_equal(scheduler.get_value(), rate)


@pytest.mark.parametrize("cls", [s.ReduceLROnPlateau, s.AdaS])
@pytest.mark.parametrize("layer", [True, False])
def test_metric_target_resume(lunar, cls, layer):
    def make():
        target = Dropout(keep_prob=0.8) if layer else Adam(learning_rate=0.8)
        return cls(target, "keep_prob" if layer else "learning_rate", patience=0)

    original = make()
    original.step(1.)
    original.step(2.)
    state = original.state_dict()
    assert state["current_value"] == original.get_value() != 0.8
    resumed = make()
    resumed.load_state_dict(state)
    assert resumed.get_value() == original.get_value()
    original.step(3.)
    resumed.step(3.)
    assert resumed.get_value() == original.get_value()


def test_plateau_legacy_best(lunar):
    scheduler = s.ReduceLROnPlateau(Adam(), "learning_rate")
    scheduler.step(2.)
    scheduler.load_state_dict(dict(scheduler.state_dict(), best=None))
    assert scheduler.best == np.inf


def test_nested_scheduler_error_precedes_optimizer_writes(lunar):
    opt = Adam()
    after = s.AdaS(opt, "learning_rate")
    opt.scheduler = s.GradualWarmup(opt, "learning_rate", 2, after_scheduler=after)
    before = opt.state_dict()
    state = opt.state_dict()
    state["learning_rate"] = 0.9
    state["scheduler"]["after_scheduler"]["current_value"] = "bad"
    with pytest.raises(ValueError, match="scheduler.after_scheduler.current_value"):
        opt.load_state_dict(state)
    np.testing.assert_equal(opt.state_dict(), before)


@pytest.mark.gpu
@pytest.mark.parametrize("destination", ["cpu", "gpu"])
def test_scheduler_device_resume(lunar, gpu, destination):
    def build():
        opt = Adam()
        opt.scheduler = s.CosineAnnealing(opt, "learning_rate", max_epochs=6)
        return opt

    def advance(model, opt, indices):
        for index in indices:
            opt.scheduler.step(index)
            _train(model, opt, 1)

    if destination == "cpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    model, opt = _model(), build()
    advance(model, opt, range(2))
    weights, saved = model.state_dict(), opt.state_dict(model)
    advance(model, opt, range(2, 5))
    if destination == "cpu":
        backend.use_cpu()
    else:
        backend.use_gpu(warmup=False)
    restored, resumed = _model(seed=171), build()
    restored.load_state_dict(weights)
    resumed.load_state_dict(saved, restored)
    # Only the comparison oracle is moved manually.
    _assert_tree(resumed.state_dict(restored), _to_cpu(saved, gpu), exact=False)
    advance(restored, resumed, range(2, 5))
    for name, param in restored.named_parameters():
        expected = dict(model.named_parameters())[name].data
        _assert_tree(param.data, _to_cpu(expected, gpu), exact=False)
    _assert_tree(resumed.state_dict(restored), _to_cpu(opt.state_dict(model), gpu), exact=False)


# Added in review F4.3-C, session 2 (D-076).
@pytest.mark.parametrize("cls,kwargs,oracle,n", CASES)
def test_scheduler_arrays_take_destination_dtype(lunar, cls, kwargs, oracle, n):
    # K-599 casts saved arrays to the working precision of the destination field.
    original = cls(Adam(learning_rate=BASE), "learning_rate", **kwargs)
    _run(original, range(3))
    state = original.state_dict()
    backend.set_dtype("float32")
    resumed = cls(Adam(learning_rate=BASE), "learning_rate", **kwargs)
    fresh = resumed.state_dict()
    resumed.load_state_dict(state)
    arrays = [name for name, value in fresh.items() if backend.is_array(value)]
    for name in arrays:
        assert state[name].dtype == np.float64
        assert resumed.state_dict()[name].dtype == np.float32, name


def test_scheduler_flag_rejects_text(lunar):
    scheduler = s.GradualWarmup(Adam(learning_rate=BASE), "learning_rate", 2)
    _run(scheduler, range(3))
    before = scheduler.state_dict()
    assert isinstance(before["finished"], bool)
    with pytest.raises(ValueError, match="finished"):
        scheduler.load_state_dict(dict(before, finished="yes", epoch=7))
    np.testing.assert_equal(scheduler.state_dict(), before)


@pytest.mark.parametrize("epoch", [1.5, True])
def test_scheduler_epoch_requires_integer(lunar, epoch):
    scheduler = s.CosineAnnealing(Adam(), "learning_rate", max_epochs=6)
    before = scheduler.state_dict()
    with pytest.raises(ValueError, match="epoch"):
        scheduler.load_state_dict(dict(before, epoch=epoch, max_epochs=12))
    np.testing.assert_equal(scheduler.state_dict(), before)


@pytest.mark.parametrize("metric", [False, True])
def test_keep_prob_strict_resume(lunar, metric):
    from lunarlearn.core import Tensor
    from lunarlearn.nn.container import Sequential
    from lunarlearn.nn.layers import Dense

    def build():
        layer = Dropout(keep_prob=0.8)
        model = Sequential(Dense(3), layer, Dense(2))
        model(Tensor(np.ones((2, 4))))
        layer.scheduler = (s.ReduceLROnPlateau(layer, "keep_prob", patience=0) if metric
                           else s.CosineAnnealing(layer, "keep_prob", max_epochs=6))
        return model, layer

    model, layer = build()
    for i in range(3):
        layer.scheduler.step(i)
    assert type(layer.keep_prob) is float
    assert "keep_prob" not in layer.state_dict()
    fresh, other = build()
    fresh.load_state_dict(model.state_dict(), strict=True)
    for i in range(3, 5):
        layer.scheduler.step(i)
        other.scheduler.step(i)
        assert other.keep_prob == layer.keep_prob


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_scheduler_target_types(lunar, request, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    opt = Adam()
    layer = Dropout(keep_prob=0.8)
    layer.lr_scale = 1.0
    s.CosineAnnealing(layer, "lr_scale", max_epochs=4).step(2)
    s.CosineAnnealing(opt, "learning_rate", max_epochs=4).step(2)
    assert type(layer.lr_scale) is float
    assert isinstance(opt.learning_rate, backend.xp.ndarray)
    assert opt.learning_rate.dtype == backend.DTYPE
