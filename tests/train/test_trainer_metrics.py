"""Epoch scores from exactly the forwards used to compute the loss."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train import Trainer
from lunarlearn.train.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lunarlearn.train.metrics import (
    CorpusBLEU, F1_score, MeanAveragePrecision, Metric, Precision, TopKAccuracy,
)


@pytest.fixture(autouse=True)
def _setup(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


def _loader(n):
    x = np.random.default_rng(n).normal(size=(n, 4)).astype(backend.DTYPE)
    return DataLoader(ArrayDataset(x, np.arange(n) % 3), batch_size=4, shuffle=False)


def _trainer(metrics, batches=None):
    criterion = CrossEntropy()

    def loss(preds, targets):
        if batches is not None:
            batches.append((preds.numpy().copy(), targets.numpy().copy()))
        return criterion(preds, targets)

    return Trainer(Sequential(Dense(3)), SGD(learning_rate=0.1), loss, metrics=metrics)


def _scores(batches):
    scores, labels = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    predicted = scores.argmax(axis=1)
    kwargs = dict(labels=range(3), zero_division=0)
    return {
        "f1": f1_score(labels, predicted, average="macro", **kwargs),
        "precision": precision_score(labels, predicted, average="weighted", **kwargs),
        "micro": f1_score(labels, predicted, average="micro", **kwargs),
        "top1": accuracy_score(labels, scores.argsort(kind="stable")[:, -1]),
    }


class _Recorder(Callback):
    def __init__(self):
        self.logs = []

    def on_epoch_end(self, trainer, **logs):
        self.logs.append(logs)


def _check_epochs(capsys, accumulation):
    def detached(preds, targets):
        assert not backend.AUTOGRAD_ENABLED
        assert not preds.requires_grad
        return preds, targets

    batches = []
    metrics = {
        "f1": Metric(F1_score(), average="macro", transform=detached),
        "precision": Metric(Precision(), average="weighted"),
        "micro": Metric(F1_score(), average="micro"),
        "top1": TopKAccuracy(k=1),
    }
    trainer = _trainer(metrics, batches)
    trainer.gradient_options["accumulation_steps"] = accumulation
    callback = _Recorder()
    trainer.register_callbacks(callback)
    train, val = _loader(9), _loader(6)
    for epoch, validation in enumerate((val, None), 1):
        batches.clear()
        trainer.train(train, validation, epochs=epoch)
        assert len(batches) == (5 if validation else 3)
        expected = _scores(batches[:3])
        validation_scores = _scores(batches[3:]) if validation else {}
        expected.update({f"val_{key}": validation_scores.get(key) for key in metrics})
        record = trainer.history.records[epoch - 1]
        output = capsys.readouterr().out
        for key, value in expected.items():
            assert record[key] == callback.logs[epoch - 1][key]
            if value is None:
                assert record[key] is None
            else:
                assert isinstance(record[key], float)
                assert record[key] == pytest.approx(value, abs=1e-12)
                assert f"{key}: {value:.4f}" in output

    batches.clear()
    loss, acc = trainer.evaluate(val)
    result = trainer.evaluate(val, return_dict=True)
    assert result == pytest.approx({"loss": loss, "acc": acc, **_scores(batches[2:])})
    assert len(trainer.history.records) == 2


@pytest.mark.parametrize("accumulation", [1, 2])
def test_epoch_metrics(capsys, accumulation):
    _check_epochs(capsys, accumulation)


@pytest.mark.gpu
def test_epoch_metrics_amp(gpu, capsys):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    _check_epochs(capsys, 2)


def test_checkpoint_and_stop(tmp_path):
    path = tmp_path / "best.npz"
    loader = _loader(7)
    trainer = _trainer({"f1": Metric(F1_score(), average="macro")})
    trainer.register_callbacks([
        EarlyStopping("val_f1", mode="max", patience=1, min_delta=1.0),
        ModelCheckpoint(path, monitor="val_f1", mode="max"),
    ])
    trainer.train(loader, loader, epochs=4)
    assert trainer.trained_epochs == 2
    records = trainer.history.records
    best = max(range(2), key=lambda i: records[i]["val_f1"])
    resumed = _trainer({"f1": Metric(F1_score(), average="macro")})
    resumed.load_state_dict(lunarlearn.load(path))
    assert resumed.history.records == records[:best + 1]
    resumed.train(loader, loader, epochs=best + 2)
    assert resumed.history.records[:best + 1] == records[:best + 1]
    assert resumed.history.records[-1]["val_f1"] == resumed.evaluate(loader, return_dict=True)["f1"]


def test_special_metric_inputs():
    def detections(preds, targets):
        # One perfect single-class detection per image.
        boxes = [np.array([[0, 0, 1, 1]]) for _ in targets.numpy()]
        labels = [np.array([0]) for _ in boxes]
        return boxes, [np.array([0.9]) for _ in boxes], labels, boxes, labels

    def tokens(preds, targets):
        return [[1, 2] for _ in targets.numpy()], [[[1, 3]] for _ in targets.numpy()]

    trainer = _trainer({
        "map": Metric(MeanAveragePrecision(1), transform=detections),
        "bleu": Metric(CorpusBLEU(max_n=1), transform=tokens),
    })
    result = trainer.evaluate(_loader(7), return_dict=True)
    assert result["map"] == pytest.approx(1.0)
    assert result["bleu"] == pytest.approx(0.5)


@pytest.mark.parametrize("name", ["", "val_f1", "loss", "acc", "epoch", "scale", "lr", "time", "trainer", "event"])
def test_invalid_name(name):
    with pytest.raises(ValueError):
        _trainer({name: TopKAccuracy(1)})


def test_invalid_average():
    with pytest.raises(ValueError):
        Metric(F1_score(), average="none")
    with pytest.raises(ValueError):
        _trainer({"f1": F1_score()})
    with pytest.raises(ValueError):
        Metric(TopKAccuracy(1), average="macro")
