"""Resume real training from an NPZ checkpoint on fresh objects."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision
from lunarlearn.nn.layers import Dense, Dropout
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim import schedulers as s
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.regularizers import L2
from lunarlearn.train.trainer import Trainer


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_scaling_factor(16)


def _build(case, seed):
    backend.set_seed(seed)
    amp.STATE = amp._AmpState()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 4)).astype(backend.DTYPE)
    y = rng.integers(3, size=12, dtype=np.int64)
    loader = DataLoader(ArrayDataset(x, y), batch_size=3 if case == "noise" else 4,
                        shuffle=case == "shuffle")
    first = Dense(5, activation="tanh")
    dropout = Dropout(keep_prob=0.8)
    stochastic = case in ("shuffle", "keep_cosine", "keep_metric")
    model = Sequential(first, dropout, Dense(3)) if stochastic else Sequential(first, Dense(3))
    batch = Tensor(x[:4])
    with backend.no_grad():
        _, acts = model(batch, return_activations=True)
    opt = Adam(learning_rate=0.01)
    if case == "epoch":
        opt.scheduler = s.CosineAnnealing(opt, "learning_rate", max_epochs=5)
    elif case == "step":
        opt.scheduler = s.Noam(opt, "learning_rate", model_dim=8, warmup_steps=3, factor=0.05)
    elif case in ("metric", "warmup"):
        metric = s.ReduceLROnPlateau(opt, "learning_rate", patience=0, threshold=10.)
        opt.scheduler = (s.GradualWarmup(opt, "learning_rate", warmup_epochs=2, after_scheduler=metric)
                         if case == "warmup" else metric)
    elif case in ("layer", "parameter"):
        owner = first if case == "layer" else first.W
        owner.scheduler = s.CosineAnnealing(owner, "lr_scale", max_epochs=5)
    elif case == "adas":
        first.W.scheduler = s.AdaS(first.W, "lr_scale", max_value=2.)
    elif case == "keep_cosine":
        dropout.scheduler = s.CosineAnnealing(dropout, "keep_prob", max_epochs=6)
    elif case == "keep_metric":
        dropout.scheduler = s.ReduceLROnPlateau(dropout, "keep_prob", patience=0, threshold=10., factor=0.8)

    trainer = Trainer(model, opt, CrossEntropy())
    if case == "noise" and seed == 11:
        trainer.gradient_options.update(accumulation_steps=3, clip_norm=0.1,
                                        grad_noise_std=0.02, grad_noise_decay=0.8)
    if case == "heads":
        aux = AuxiliaryClassifier(0, Dense(3), CrossEntropy(), weight=0.5)
        aux.head(acts[0])
        aux.scheduler = s.CosineAnnealing(aux, "weight", max_epochs=5)
        trainer.deep_supervision = DeepSupervision()
        trainer.deep_supervision.add(aux)
    if case == "penalty":
        trainer.regularization(L2(lam=0.01 if seed == 11 else 0.02))
    return trainer, loader


def _result(trainer):
    state = trainer.state_dict()
    state.pop("rng")
    for record in state["history"]["extra"]["records"]:
        record.pop("time")
    return state


def _compare(actual, expected, *, exact):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _compare(actual[key], expected[key], exact=exact)
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            _compare(a, b, exact=exact)
    elif isinstance(expected, (str, bool, int)) or expected is None:
        assert actual == expected
    else:
        if backend.is_array(expected):
            assert backend.is_array(actual)
            assert backend.device_of(actual) == backend.get_device()
            assert actual.dtype == expected.dtype
            expected = backend.to_device(expected, "cpu")
            actual = backend.to_device(actual, "cpu")
        if exact:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def _resume(path, case, epoch, destination=None):
    if destination is None:
        # The CPU reference never takes a checkpoint during training.
        reference, batches = _build(case, 11)
        reference.train(batches, epochs=4)
        expected = _result(reference)

    source, loader = _build(case, 11)
    if case == "amp":
        amp.STATE.scaler.scale = 2.**19
        amp.STATE.scaler.step = 3
    source.train(loader, epochs=epoch)
    lunarlearn.save(source, path)
    if case == "amp":
        assert source.trained_steps < epoch * len(loader)
        assert amp.STATE.scaler.scale < 2.**19
    if destination is not None:
        # Checkpointing restarts CuPy on a shared continuation seed.
        source.train(loader, epochs=4)
        expected = _result(source)
        if destination == "cpu":
            backend.use_cpu()
        else:
            backend.use_gpu(warmup=False)
        backend.set_dtype("float32")

    target, batches = _build(case, 97)
    options = target.gradient_options
    target.load_state_dict(lunarlearn.load(path))
    assert target.gradient_options is options is target.grad_processor.options
    assert target.trained_epochs == epoch
    target.train(batches, epochs=4)
    if case == "noise":
        assert target.trained_steps == target.grad_processor.optimizer_steps == 8
    _compare(_result(target), expected, exact=destination is None)


@pytest.mark.parametrize("epoch", [1, 2])
@pytest.mark.parametrize("case", [
    "epoch", "step", "metric", "warmup", "layer", "parameter", "keep_cosine", "keep_metric",
    "noise", "shuffle", "heads", "penalty",
])
def test_cpu_resume(tmp_path, case, epoch):
    _resume(tmp_path / "run.npz", case, epoch)


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["shuffle", "amp"])
def test_gpu_resume(gpu, tmp_path, case):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(case == "amp")
    _resume(tmp_path / "run.npz", case, 2, "gpu")


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-605")
def test_cpu_checkpoint_resumes_shuffle_and_noise_on_gpu(gpu, tmp_path):
    backend.use_cpu()
    backend.set_dtype("float32")
    source, loader = _build("noise", 11)
    loader.shuffle = True
    source.train(loader, epochs=1)
    path = tmp_path / "run.npz"
    lunarlearn.save(source, path)

    backend.use_gpu(warmup=False)
    results = []
    for seed in (5, 6):
        target, batches = _build("noise", seed)
        batches.shuffle = True
        target.load_state_dict(lunarlearn.load(path))
        target.train(batches, epochs=2)
        assert target.trained_epochs == 2
        results.append(_result(target))
    _compare(results[0], results[1], exact=True)


@pytest.mark.gpu
@pytest.mark.parametrize("destination", ["cpu", "gpu"])
@pytest.mark.parametrize("case", ["plain", "adas"])
def test_cross_device(gpu, tmp_path, destination, case):
    if destination == "cpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    _resume(tmp_path / "run.npz", case, 2, destination)


@pytest.mark.parametrize("damage,error,path", [
    ("architecture", ValueError, r"model\.0\.W\.master_data"),
    ("order", ValueError, r"model\.0"),
    ("type", ValueError, r"optimizer\._type"),
    ("missing", KeyError, "optimizer"),
    ("moment", ValueError, r"optimizer\.state\.0\.W\.m"),
    ("extra", KeyError, "unexpected_field"),
    ("module", ValueError, "history"),
    ("class", ValueError, "history"),
    ("option", KeyError, r"gradient_options\.typo"),
    ("rng", ValueError, "rng.numpy"),
    ("scale", ValueError, "amp_scaler.step"),
    ("processor", ValueError, "gradient_processor.optimizer_steps"),
])
def test_bad_checkpoint_is_atomic(damage, error, path):
    source, loader = _build("shuffle", 11)
    source.train(loader, epochs=2)
    state = source.state_dict()
    target, batches = _build("shuffle", 97)
    target.train(batches, epochs=1)
    if damage == "architecture":
        other = Sequential(Dense(6), Dropout(), Dense(3))
        other(Tensor(np.ones((4, 4))))
        state["model"] = other.state_dict()
    elif damage == "order":
        state["model"]["0"], state["model"]["1"] = state["model"]["1"], state["model"]["0"]
    elif damage == "type":
        state["optimizer"]["_type"] = "SGD"
    elif damage == "missing":
        del state["optimizer"]
    elif damage == "moment":
        state["optimizer"]["state"]["0.W"]["m"] = np.ones(7)
    elif damage == "extra":
        state["unexpected_field"] = 1
    elif damage in ("module", "class"):
        state["history"][damage] = "unknown"
    elif damage == "option":
        state["gradient_options"]["typo"] = 1
    elif damage == "rng":
        state["rng"]["numpy"]["keys"] = np.ones(2)
    elif damage == "scale":
        state["amp_scaler"]["step"] = 0
    elif damage == "processor":
        state["gradient_processor"]["optimizer_steps"] = -1
    before = target.state_dict()
    with pytest.raises(error, match=path):
        target.load_state_dict(state)
    np.testing.assert_equal(target.state_dict(), before)


@pytest.mark.parametrize("field,value,path", [
    ("_type", "Sequential", "Trainer"),
    ("trained_epochs", -1, "trained_epochs"),
    ("trained_epochs", 1.5, "trained_epochs"),
    ("trained_steps", True, "trained_steps"),
    ("accumulation_steps", 0, r"gradient_options\.accumulation_steps"),
    ("clip_norm", "large", r"gradient_options\.clip_norm"),
    ("centralize", 1, r"gradient_options\.centralize"),
])
def test_bad_training_field_is_atomic(field, value, path):
    source, loader = _build("noise", 11)
    source.train(loader, epochs=1)
    state = source.state_dict()
    if field in source.gradient_options:
        state["gradient_options"][field] = value
    else:
        state[field] = value
    target, batches = _build("noise", 97)
    target.train(batches, epochs=2)
    before = target.state_dict()
    with pytest.raises(ValueError, match=path):
        target.load_state_dict(state)
    np.testing.assert_equal(target.state_dict(), before)


def test_load_restores_rng_snapshot():
    # On CPU the snapshot has no side effects, so it can be read back exactly.
    source, loader = _build("shuffle", 11)
    source.train(loader, epochs=1)
    state = source.state_dict()
    target, _ = _build("shuffle", 97)
    target.load_state_dict(state)
    np.testing.assert_equal(backend._rng_state(), state["rng"])


def test_loaded_history_does_not_share_the_snapshot():
    source, loader = _build("epoch", 11)
    source.train(loader, epochs=1)
    state = source.state_dict()
    records = [dict(record) for record in state["history"]["extra"]["records"]]
    target, batches = _build("epoch", 97)
    target.load_state_dict(state)
    target.train(batches, epochs=3)
    assert len(target.history.records) == 3
    assert state["history"]["extra"]["records"] == records


def test_epoch_boundaries():
    trainer, batches = _build("plain", 11)
    initial = trainer.state_dict()
    saved = []

    def check_batch(owner, **kwargs):
        with pytest.raises(RuntimeError, match="epoch"):
            owner.state_dict()
        with pytest.raises(RuntimeError, match="epoch"):
            owner.load_state_dict(initial)

    def save_epoch(owner, **kwargs):
        saved.append(owner.state_dict())

    trainer.register_hook("on_batch_end", check_batch)
    trainer.register_hook("on_epoch_end", save_epoch)
    trainer.train(batches, epochs=1)
    assert len(saved) == 1
    assert saved[0]["trained_epochs"] == len(saved[0]["history"]["extra"]["records"]) == 1
    with pytest.raises(ValueError, match="no batches"):
        trainer.train([], epochs=2)
    trainer.load_state_dict(initial)
    assert trainer.state_dict()["history"] is None


def test_unowned_scheduler():
    trainer, _ = _build("plain", 11)
    trainer.scheduler_manager.register(s.CosineAnnealing(trainer.optimizer, "learning_rate", max_epochs=4))
    with pytest.raises(ValueError, match="without an owner"):
        trainer.state_dict()


@pytest.mark.slow
def test_new_process(tmp_path):
    trainer, batches = _build("shuffle", 11)
    checkpoint = tmp_path / "checkpoint.npz"
    output = tmp_path / "result.npz"
    script = tmp_path / "resume.py"

    def save_after_two(owner, **kwargs):
        if owner.trained_epochs == 2:
            lunarlearn.save(owner, checkpoint)

    trainer.register_hook("on_epoch_end", save_after_two)
    trainer.train(batches, epochs=4)
    script.write_text(f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from tests.train.test_trainer_state import _build, _result, backend, lunarlearn
backend.use_cpu()
backend.set_dtype("float64")
backend.set_mixed_precision(False)
trainer, loader = _build("shuffle", 97)
trainer.load_state_dict(lunarlearn.load(sys.argv[1]))
trainer.train(loader, epochs=4)
lunarlearn.save(_result(trainer), sys.argv[2])
""", encoding="utf-8")
    run = subprocess.run([sys.executable, script, checkpoint, output], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    _compare(lunarlearn.load(output), _result(trainer), exact=True)
