"""EMA oracles for optimizer steps, validation, sampling and resumption."""

import numpy as np
import pytest
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import kernels
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm, Dense
from lunarlearn.nn.module import Module
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.normalization import SpectralNorm
from lunarlearn.nn.optim.optimizers import SGD, Adam, AdamW
from lunarlearn.train.callbacks import Callback, ModelCheckpoint, ModelEMA
from lunarlearn.train import Trainer
from lunarlearn.train.metrics import F1_score, Metric
from lunarlearn.train.models import nlp
from tests.helpers import assert_close_torch, to_torch
from tests.train.test_trainer import _LR, _classifier, _data, _linear, _loader


@pytest.fixture(autouse=True)
def _setup(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


@pytest.mark.parametrize("decay", [-0.01, 1, 1.1, np.nan])
def test_decay(decay):
    with pytest.raises(ValueError, match="decay"):
        ModelEMA(decay)


def test_lazy():
    model = Sequential(Dense(2))
    ema = ModelEMA()
    assert isinstance(ema, Callback)
    with pytest.raises(RuntimeError, match="forward"):
        ema.update(model)
    with pytest.raises(RuntimeError, match="forward"), ema.average_weights(model):
        pytest.fail("A lazy model cannot be sampled")


@pytest.mark.parametrize("optimizer,reference", [(SGD, torch.optim.SGD), (Adam, torch.optim.Adam)])
def test_thirty_steps(optimizer, reference):
    trainer, layer = _classifier(optimizer)
    net = torch.nn.Linear(2, 3).double()
    net.weight.data.copy_(to_torch(layer.W.data))
    net.bias.data.copy_(to_torch(layer.b.data).flatten())
    opt = reference(net.parameters(), lr=_LR)
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.82))
    data = _data(90)
    x, y = map(to_torch, data)
    for inputs, labels in zip(x.split(3), y.split(3), strict=True):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(inputs), labels).backward()
        opt.step()
        avg.update_parameters(net)

    ema = ModelEMA(0.82)
    trainer.register_callbacks(ema)
    trainer.train(_loader(data))
    assert trainer.trained_steps == 30
    ema.copy_to(trainer.model)
    assert_close_torch(layer.W.data, avg.module.weight, atol=1e-12, rtol=1e-10)
    assert_close_torch(layer.b.data[0], avg.module.bias, atol=1e-12, rtol=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("decay", [0.99, 0.999, 0.9999])
def test_constant_weight(lunar, gpu, dtype, decay):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    trainer, weight, _ = _linear([1])
    ema = ModelEMA(decay)
    for _ in range(50):
        ema.update(trainer.model)
    ema.copy_to(trainer.model)
    assert weight.data.dtype == gpu.dtype(dtype)
    assert weight.data.item() == 1


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("gpu", marks=[
        pytest.mark.gpu,
    ]),
])
def test_default_decay(lunar, request, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    trainer, weight, _ = _linear([1])
    net = torch.nn.Linear(1, 1, bias=False).float()
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    ema = ModelEMA()
    for step in range(30):
        weight.data.fill(10 * step)
        net.weight.data.fill_(10 * step)
        avg.update_parameters(net)
        ema.update(trainer.model)
    ema.copy_to(trainer.model)
    assert_close_torch(weight.data, avg.module.weight, rtol=2e-6, atol=1e-6)


def test_unused_lazy_layer():
    model = Sequential(Dense(2))
    model.branch = Module()
    model.branch.unused = Dense(3)
    model(Tensor(np.eye(2)))
    with pytest.raises(RuntimeError, match=r"branch\.unused"):
        ModelEMA().update(model)


def test_scalar_resume(tmp_path):
    model = Module()
    model.logit_scale = Parameter(np.array(2.0))
    ema = ModelEMA(0.8)
    expected = 2.0
    for step, value in enumerate([2., -4., 7., 1., 9., -2.]):
        if step == 3:
            lunarlearn.save(ema, tmp_path / "scalar")
            ema = ModelEMA()
            ema.load_state_dict(lunarlearn.load(tmp_path / "scalar"))
        model.logit_scale.data.fill(value)
        ema.update(model)
        expected = 0.8 * expected + 0.2 * value
    ema.copy_to(model)
    assert model.logit_scale.data.shape == ()
    assert model.logit_scale.data.item() == pytest.approx(expected, abs=1e-14)


def test_spectral_buffer(tmp_path):
    x = Tensor(np.eye(2))
    source, target = [Dense(2, bias=False).set_param("W", normalization=SpectralNorm) for _ in range(2)]
    for layer in (source, target):
        layer(x)
        layer.eval()
        layer.W.data[...] = np.diag([3., 1.])
        layer.W.normalization.u.data[...] = [[0.], [1.]]
    ema = ModelEMA()
    ema.update(source)
    u = source.W.normalization.u.data
    u[...] = [[0.6], [0.8]]
    latest = u.copy()
    ema.update(source)
    u[...] = [[1.], [0.]]
    original = u.copy()
    with ema.average_weights(source):
        np.testing.assert_array_equal(u, latest)
        expected = source(x).data.copy()
    np.testing.assert_array_equal(u, original)
    source.train()
    with ema.average_weights(source):
        source(x)
        assert not np.array_equal(u, latest)
    np.testing.assert_array_equal(u, original)
    lunarlearn.save(ema, tmp_path / "spectral")
    restored = ModelEMA()
    restored.load_state_dict(lunarlearn.load(tmp_path / "spectral"))
    for callback in (ema, restored):
        target.W.normalization.u.data[...] = [[0.], [1.]]
        callback.copy_to(target)
        np.testing.assert_array_equal(target.W.normalization.u.data, latest)
        np.testing.assert_array_equal(target(x).data, expected)


def test_batchnorm_buffers():
    bn = BatchNorm(1)
    net = torch.nn.BatchNorm1d(2).double()
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.75), use_buffers=False)
    ema = ModelEMA(0.75)
    for scale in (1, 3, 5):
        x = scale * np.arange(8, dtype=float).reshape(4, 2)
        bn(Tensor(x))
        net(to_torch(x))
        bn.W.data.fill(scale)
        net.weight.data.fill_(scale)
        avg.update_parameters(net)
        ema.update(bn)
    bn.running_mean.fill(-1)
    bn.running_var.fill(-2)
    with ema.average_weights(bn):
        assert_close_torch(bn.W.data[0], avg.module.weight)
        assert_close_torch(bn.running_mean[0], avg.module.running_mean)
        assert_close_torch(bn.running_var[0], avg.module.running_var)
    np.testing.assert_array_equal(bn.running_mean, -1)
    np.testing.assert_array_equal(bn.running_var, -2)
    ema.copy_to(bn)
    assert_close_torch(bn.running_mean[0], avg.module.running_mean)


def test_shared_frozen_weight():
    a, b = Dense(2), Dense(2)
    model = Sequential(a, b)
    model(Tensor(np.eye(2)))
    b.W = a.W
    a.W.frozen = True
    ema = ModelEMA(0.75)
    a.W.data.fill(2)
    ema.update(model)
    a.W.data.fill(6)
    with ema.average_weights(model):
        np.testing.assert_array_equal(b.W.data, 2)
    ema.update(model)
    ema.copy_to(model)
    np.testing.assert_array_equal(a.W.data, 3)
    assert b.W is a.W and a.W.frozen


@pytest.mark.parametrize("validation", [False, True])
def test_accumulation(validation):
    trainer, weight, batches = _linear([1, 1, 1, 2, 2, 2, 4])
    trainer.gradient_options["accumulation_steps"] = 3
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    trainer.train(batches, batches if validation else None)
    assert trainer.trained_steps == 3
    expected = 0.75 * (0.75 * (1 - _LR) + 0.25 * (1 - 3 * _LR)) + 0.25 * (1 - 7 * _LR)
    if validation:
        assert trainer.history.records[0]["val_loss"] == pytest.approx(expected * 13 / 7)
    ema.copy_to(trainer.model)
    assert weight.data.item() == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_validation_and_checkpoint(enabled, tmp_path):
    trainer, layer = _classifier()
    batches = _loader(_data(6))
    ema = ModelEMA(0.75, use_for_eval=enabled)
    path = tmp_path / "best.npz"
    snapshots = []

    class Legacy:
        def on_batch_end(self, trainer, **logs):
            snapshots.append(layer.W.data.copy())

        def noop(self, trainer, **logs):
            pass

        on_train_start = on_epoch_start = on_batch_start = on_epoch_end = on_train_end = noop

    trainer.register_callbacks([Legacy(), ema, ModelCheckpoint(path)])
    trainer.train(batches, batches)
    np.testing.assert_array_equal(layer.W.data, snapshots[-1])
    other, restored = _classifier()
    ModelCheckpoint.load(path, other.model)
    np.testing.assert_array_equal(restored.W.data, snapshots[-1])
    with ema.average_weights(trainer.model):
        np.testing.assert_allclose(layer.W.data, 0.75 * snapshots[0] + 0.25 * snapshots[1])
        averaged = trainer.evaluate(batches)[0]
    normal = trainer.evaluate(batches)[0]
    assert abs(normal - averaged) > 1e-5
    assert trainer.history.records[0]["val_loss"] == pytest.approx(averaged if enabled else normal)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupted_validation(error):
    trainer, weight, batches = _linear([1, 2])
    trainer.register_callbacks(ModelEMA(0.75))
    events = []
    trainer.register_hook("on_validation_start", lambda t, epoch: events.append(("start", epoch)))
    trainer.register_hook("on_validation_end", lambda t, epoch: events.append(("end", epoch)))

    def interrupted():
        assert weight.data.item() == 1 - 1.5 * _LR
        raise error("interrupted")
        yield

    with pytest.raises(error, match="interrupted"):
        trainer.train(batches, interrupted())
    assert events == [("start", 0), ("end", 0)]
    assert weight.data.item() == 1 - 3 * _LR


def test_resume(tmp_path):
    trainer, _ = _classifier(Adam)
    batches = _loader(_data(12))
    ema = ModelEMA(0.8, use_for_eval=False)
    trainer.register_callbacks(ema)
    trainer.train(batches)
    lunarlearn.save(trainer, tmp_path / "trainer")
    lunarlearn.save(ema, tmp_path / "ema")
    other, _ = _classifier(Adam)
    restored = ModelEMA()
    other.load_state_dict(lunarlearn.load(tmp_path / "trainer"))
    restored.load_state_dict(lunarlearn.load(tmp_path / "ema"))
    assert not restored.use_for_eval
    other.register_callbacks(restored)
    for run, callback in [(trainer, ema), (other, restored)]:
        run.train(batches, epochs=3)
        callback.copy_to(run.model)
    for a, b in zip(trainer.model.parameters(), other.model.parameters(), strict=True):
        np.testing.assert_array_equal(a.data, b.data)


@pytest.mark.gpu
def test_amp_rejection(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(16)
    trainer, weight, batches = _linear([1, 2, float("inf")])
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    trainer.train(batches)
    assert trainer.trained_steps == 2
    assert amp.STATE.scaler.scale == 8
    ema.copy_to(trainer.model)
    assert weight.data.dtype == gpu.float32
    assert weight.data.item() == 1 - 1.5 * _LR


@pytest.mark.gpu
def test_move(lunar, gpu):
    lunar.set_dtype("float32")
    trainer, weight, _ = _linear([1])
    ema = ModelEMA(0.75)
    ema.update(trainer.model)
    trainer.model.to("gpu")
    weight.data.fill(5)
    ema.update(trainer.model)
    with ema.average_weights(trainer.model):
        assert isinstance(weight.data, gpu.ndarray)
        assert weight.data.item() == 2
    assert weight.data.item() == 5
    trainer.model.to("cpu")
    ema.copy_to(trainer.model)
    np.testing.assert_array_equal(weight.data, 2)


# Cases added by the cross review (F7.3-C)


def test_average_weights_restores_after_error():
    layer = Dense(2)
    layer(Tensor(np.eye(2)))
    layer.W.data.fill(1)
    ema = ModelEMA(0.5)
    ema.update(layer)
    layer.W.data.fill(3)
    with pytest.raises(RuntimeError, match="sampling"), ema.average_weights(layer):
        np.testing.assert_array_equal(layer.W.data, 1)
        raise RuntimeError("sampling")
    np.testing.assert_array_equal(layer.W.data, 3)


def test_second_train_call_with_accumulation():
    # The first batch of the second call completes no step, so it must not count again.
    trainer, weight, batches = _linear([1, 1, 2, 2])
    trainer.gradient_options["accumulation_steps"] = 2
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    trainer.train(batches)
    trainer.train(batches, epochs=2)
    param = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    avg = AveragedModel(torch.nn.ParameterList([param]), multi_avg_fn=get_ema_multi_avg_fn(0.75))
    for grad in (1, 2, 1, 2):
        param.data -= _LR * grad
        avg.update_parameters(torch.nn.ParameterList([param]))
    ema.copy_to(trainer.model)
    assert_close_torch(weight.data[0], avg.module[0])


def test_validation_before_first_step():
    # Every group is rejected, so validation has no average to install.
    trainer, weight, _ = _linear([1])
    x = np.full((1, 1), np.inf)
    ema = ModelEMA()
    trainer.register_callbacks(ema)
    trainer.train([(x, np.zeros(1, dtype=np.int64))], _loader((np.full((1, 1), 2.0), np.zeros(1, dtype=np.int64))))
    assert trainer.trained_steps == 0
    assert trainer.history.records[0]["val_loss"] == 2
    assert weight.data.item() == 1


def test_validation_metrics_use_average():
    trainer, layer = _classifier()
    trainer.metrics = {"f1": Metric(F1_score(), average="macro")}
    seen = []

    def forward(x, call=trainer.model.forward):
        if not trainer.model.training:
            seen.append(layer.W.data.copy())
        return call(x)

    trainer.model.forward = forward
    ema = ModelEMA(0.75)
    trainer.register_callbacks(ema)
    batches = _loader(_data(6))
    trainer.train(batches, batches)
    with ema.average_weights(trainer.model):
        assert len(seen) == 2
        for weights in seen:
            np.testing.assert_array_equal(weights, layer.W.data)


def test_state_is_independent(tmp_path):
    bn = BatchNorm(1)
    bn(Tensor(np.arange(8.0).reshape(4, 2)))
    ema = ModelEMA(0.75)
    ema.update(bn)
    lunarlearn.save(ema, tmp_path / "ema")
    state = ema.state_dict()
    restored = ModelEMA()
    restored.load_state_dict(state)
    expected = {name: getattr(bn, name).data.copy() for name in ("W", "b")}
    expected.update((name, getattr(bn, name).copy()) for name in ("running_mean", "running_var"))
    # Neither the source nor the loaded callback may share arrays with the snapshot.
    for group in (state["weights"], state["buffers"]):
        for value in group.values():
            value.fill(-1)
    from_file = ModelEMA()
    from_file.load_state_dict(lunarlearn.load(tmp_path / "ema"))
    for callback in (ema, restored, from_file):
        for param in bn.parameters():
            param.data.fill(-2)
        bn.running_mean.fill(-2)
        bn.running_var.fill(-2)
        callback.copy_to(bn)
        for name, value in expected.items():
            actual = getattr(bn, name)
            np.testing.assert_array_equal(actual.data if name in ("W", "b") else actual, value)


def test_mismatched_model():
    model, wider, unbiased = Dense(2), Dense(2), Dense(2, bias=False)
    # Weights of shape (2, 1) would broadcast silently to (2, 3).
    x = np.ones((2, 1))
    model(Tensor(x))
    wider(Tensor(np.eye(3)))
    unbiased(Tensor(x))
    ema = ModelEMA()
    with pytest.raises(RuntimeError, match="update"):
        ema.copy_to(model)
    ema.update(model)
    before = wider.W.data.copy(), unbiased.W.data.copy()
    for use in (ema.update, ema.copy_to):
        with pytest.raises(ValueError, match="shape"):
            use(wider)
        with pytest.raises(ValueError, match="names"):
            use(unbiased)
    np.testing.assert_array_equal(wider.W.data, before[0])
    np.testing.assert_array_equal(unbiased.W.data, before[1])


def test_loaded_average_follows_model_dtype(lunar):
    source = Dense(2)
    source(Tensor(np.eye(2)))
    ema = ModelEMA(0.75)
    ema.update(source)
    lunar.set_dtype("float32")
    model = Dense(2)
    model(Tensor(np.eye(2)))
    ema.update(model)
    assert {value.dtype for value in ema.state_dict()["weights"].values()} == {np.dtype("float32")}


def test_validation_end_order_after_failure():
    trainer, weight, batches = _linear([1, 2])
    events = []

    class Failing(Callback):
        def on_validation_end(self, trainer, **logs):
            events.append("first")
            raise RuntimeError("cleanup")

    class Last(Callback):
        def on_validation_end(self, trainer, **logs):
            events.append(("last", weight.data.item()))

    trainer.register_hook("on_validation_end", lambda t, epoch: events.append("hook"))
    trainer.register_callbacks([Failing(), ModelEMA(0.75), Last()])
    with pytest.raises(RuntimeError, match="cleanup"):
        trainer.train(batches, batches)
    # Later handlers still run, in the order of D-124, and the weights are back.
    assert events == ["hook", "first", ("last", 1 - 3 * _LR)]


@pytest.mark.parametrize("build,options", [
    (nlp.GPT2, {}), (nlp.LLaMA, dict(n_kv_heads=2, ff_dim=13)), (nlp.BERT, dict(use_nsp_head=False)),
])
def test_language_models(build, options):
    # One stack of blocks must not leave a layer that the callback would reject.
    model = build(vocab_size=11, d_model=8, n_heads=2, n_layers=2, max_len=6, keep_prob=1.0, **options)
    trainer = Trainer(model, SGD(learning_rate=0.5), CrossEntropy(axis=-1))
    ids = np.random.randint(11, size=(2, 3, 7))
    batches = [(Tensor(x[:, :-1], dtype=np.int64), Tensor(x[:, 1:], dtype=np.int64)) for x in ids]
    history, validated = [], []

    class Record(Callback):
        def on_batch_end(self, trainer, **logs):
            history.append([p.data.copy() for p in model.parameters()])

    def forward(x, call=model.forward):
        if not model.training and history:
            validated.append([p.data.copy() for p in model.parameters()])
        return call(x)

    model.forward = forward
    trainer.register_callbacks([Record(), ModelEMA(0.75)])
    trainer.train(batches, batches)

    first, second = history
    net = torch.nn.ParameterList([torch.nn.Parameter(to_torch(p)) for p in first])
    average = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.75))
    average.update_parameters(net)
    with torch.no_grad():
        for p, value in zip(net, second, strict=True):
            p.copy_(to_torch(value))
    average.update_parameters(net)
    assert len(validated) == 2
    for weights in validated:
        for value, reference in zip(weights, average.module, strict=True):
            assert_close_torch(value, reference, atol=1e-14, rtol=1e-14)
    for p, value in zip(model.parameters(), second, strict=True):
        np.testing.assert_array_equal(p.data, value)


# SwiGLU computed by one fused GPU kernel (K-1052)


def _llama_steps(ids, start=None, mixed=False, use_trainer=False):
    """Take two AdamW steps and return the initial weights, those after each step, and the averages."""
    model = nlp.LLaMA(vocab_size=11, d_model=8, n_heads=2, n_kv_heads=2, n_layers=2, ff_dim=13, max_len=6)
    batches = [(Tensor(x[:, :-1], dtype=np.int64), Tensor(x[:, 1:], dtype=np.int64)) for x in ids]
    model(batches[0][0])
    if start is not None:
        for p, value in zip(model.parameters(), start, strict=True):
            p.data[...] = Tensor(value, dtype=p.data.dtype).data

    def weights():
        return [to_torch(p.data).double().numpy().copy() for p in model.parameters()]

    # The first step is lr * g / (|g| + eps), so it multiplies a rounding error of g by up to
    # lr / eps. A large epsilon keeps this factor at 0.5.
    optimizer = AdamW(learning_rate=0.05, epsilon=0.1)
    loss_fn = CrossEntropy(axis=-1)
    ema = ModelEMA(0.75)
    history = [weights()]
    if use_trainer:
        class Record(Callback):
            def on_batch_end(self, trainer, **logs):
                history.append(weights())

        trainer = Trainer(model, optimizer, loss_fn)
        trainer.register_callbacks([Record(), ema])
        trainer.train(batches, batches, epochs=1, train_amp=mixed, eval_amp=mixed)
        assert trainer.trained_steps == 2
        assert np.isfinite(trainer.history.records[0]["val_loss"])
    else:
        for x, y in batches:
            optimizer.zero_grad(model.parameters())
            with amp.autocast(enabled=mixed):
                loss = loss_fn(model(x), y)
            amp.scale_loss(loss).backward()
            amp.step_if_ready(optimizer, model)
            amp.update_scale()
            ema.update(model)
            history.append(weights())
    ema.copy_to(model)
    return *history, weights()


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-1052")
@pytest.mark.parametrize("use_trainer", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_fused_swiglu(lunar, gpu, monkeypatch, use_trainer, mixed):
    calls = []

    def swiglu(*args, call=kernels.swiglu):
        calls.append(args[0].dtype)
        return call(*args)

    monkeypatch.setattr(kernels, "swiglu", swiglu)
    ids = np.random.randint(11, size=(2, 3, 7))
    start, _, _, reference = _llama_steps(ids)
    assert not calls

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(mixed)
    lunar.set_scaling_factor(16)
    initial, first, second, average = _llama_steps(ids, start, mixed, use_trainer)

    # Forward and backward of both steps must use the kernel in each of the two blocks.
    assert calls.count(gpu.float16 if mixed else gpu.float32) >= 8
    for w0, w1, w2, actual, expected in zip(initial, first, second, average, reference, strict=True):
        assert np.abs(w2 - w0).max() > 1e-3
        np.testing.assert_allclose(actual, 0.75 * w1 + 0.25 * w2, rtol=3e-7, atol=3e-8)
        # float16 activations round to about 1e-3, float32 ones to about 1e-7.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3 if mixed else 1e-6)
