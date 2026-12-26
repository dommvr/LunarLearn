"""Epoch scores from exactly the forwards used to compute the loss."""

import numpy as np
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, top_k_accuracy_score

import lunarlearn
from lunarlearn.amp import amp
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.collate import collate_pad_fields
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision
from lunarlearn.nn.module import Module
from lunarlearn.nn.layers import Dense, ReLU
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.nn.transformer.transformer import Transformer
from lunarlearn.train import Trainer
from lunarlearn.train.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lunarlearn.train.metrics import (
    CorpusBLEU, DiceCoefficient, F1_score, IoU, MeanAveragePrecision, Metric, Precision, TopKAccuracy,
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


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_epoch_metrics_random_batches(seed):
    # Review F4.7-C: unequal class support (weighted differs from macro), a partial last batch
    # with nonzero validation scores and three epochs in one train() call. One F1 object serves
    # two names, its template holds stale counts, and a hook evaluates in the middle of epochs.
    rng = np.random.default_rng(seed)

    def loader(n):
        x = rng.normal(size=(n, 5)).astype(backend.DTYPE)
        y = rng.choice(4, size=n, p=[0.45, 0.3, 0.15, 0.1])
        return DataLoader(ArrayDataset(x, y), batch_size=5, shuffle=True)

    train, val = loader(23), loader(13)  # 5+5+5+5+3 and 5+5+3 samples
    batches, recording = [], [True]
    criterion = CrossEntropy()

    def loss(preds, targets):
        if recording[0]:
            batches.append((preds.numpy().copy(), targets.numpy().copy()))
        return criterion(preds, targets)

    f1 = F1_score()
    f1.update(np.eye(4)[[0, 1, 2]], np.array([3, 3, 3]))  # Stale state must not leak into a pass.
    metrics = {
        "f1": Metric(f1, average="macro"),
        "weighted": Metric(f1, average="weighted"),
        "precision": Metric(Precision(), average="micro"),
        "top2": TopKAccuracy(k=2),
    }
    model = Sequential(Dense(8), ReLU(), Dense(4))
    trainer = Trainer(model, Adam(learning_rate=0.05), loss, metrics=metrics)

    def hook(trainer, **logs):
        recording[0] = False
        trainer.evaluate(val, return_dict=True)
        recording[0] = True

    trainer.register_hook("on_batch_end", hook)
    trainer.train(train, val, epochs=3)
    assert len(batches) == 3 * (5 + 3)

    def oracle(parts):
        scores, labels = (np.concatenate(part) for part in zip(*parts, strict=True))
        predicted = scores.argmax(axis=1)
        kwargs = dict(labels=range(4), zero_division=0)
        return {
            "f1": f1_score(labels, predicted, average="macro", **kwargs),
            "weighted": f1_score(labels, predicted, average="weighted", **kwargs),
            "precision": precision_score(labels, predicted, average="micro", **kwargs),
            "top2": top_k_accuracy_score(labels, scores, k=2, labels=range(4)),
        }

    for epoch, record in enumerate(trainer.history.records):
        parts = batches[8 * epoch:8 * (epoch + 1)]
        expected = oracle(parts[:5])
        expected.update({f"val_{key}": value for key, value in oracle(parts[5:]).items()})
        for key, value in expected.items():
            assert record[key] == pytest.approx(value, abs=1e-12), (epoch, key)

    batches.clear()
    result = trainer.evaluate(val, return_dict=True)
    assert result == pytest.approx({"loss": result["loss"], "acc": result["acc"], **oracle(batches)}, abs=1e-12)


@pytest.mark.parametrize("name", [
    pytest.param("ppl",
                 ),
    pytest.param("fid",
                 ),
    pytest.param("bleu",
                 ),
    pytest.param("inception",
                 ),
])
def test_dataset_metrics(name):
    import torch
    from scipy.linalg import sqrtm
    from scipy.special import rel_entr, softmax

    from lunarlearn.train.metrics import FID, InceptionScore, Perplexity

    def features(preds, targets):
        return preds, np.eye(3)[targets.numpy().astype(int)]

    def tokens(preds, targets):
        labels = targets.numpy().astype(int)
        return [[0, int(y)] for y in labels], [[[0, 2]] for _ in labels]

    def reference(batches):
        scores, labels = (np.concatenate(parts) for parts in zip(*batches, strict=True))
        labels = labels.astype(np.int64)
        if name == "ppl":
            loss = torch.nn.functional.cross_entropy(torch.from_numpy(scores), torch.from_numpy(labels))
            return np.exp(loss.item())
        if name == "bleu":
            return (1 + np.mean(labels == 2)) / 2
        if name == "inception":
            p = softmax(scores, axis=1)
            return np.exp(rel_entr(p, p.mean(0)).sum() / len(p))
        targets = np.eye(3)[labels]
        a, b = np.cov(scores.T), np.cov(targets.T)
        return np.sum((scores.mean(0) - targets.mean(0))**2) + np.trace(a + b - 2 * sqrtm(a @ b)).real

    metrics = {
        "ppl": Metric(Perplexity()),
        "inception": Metric(InceptionScore()),
        "fid": Metric(FID(), transform=features),
        "bleu": Metric(CorpusBLEU(max_n=1), transform=tokens),
    }
    batches = []
    trainer = _trainer({name: metrics[name]}, batches)
    train, val = _loader(9), _loader(6)
    trainer.train(train, val, epochs=1)
    assert [len(x) for x, _ in batches] == [4, 4, 1, 4, 2]
    record = trainer.history.records[0]
    # The one-hot covariance has a zero eigenvalue.
    tol = 1e-6 if name == "fid" else 1e-10
    assert record[name] == pytest.approx(reference(batches[:3]), rel=tol)
    assert record["val_" + name] == pytest.approx(reference(batches[3:]), rel=tol)
    batches.clear()
    result = trainer.evaluate(val, return_dict=True)
    assert result[name] == pytest.approx(reference(batches), rel=tol)


class _Scale(Module):
    def __init__(self):
        super().__init__()
        self.scale = Parameter([1.0])

    def forward(self, x, return_activations=False, activations_mode=None):
        scores = x * self.scale
        return (scores, {"scores": scores}) if return_activations else scores


def _check_positions(spatial, axis, ignored, heads=False):
    rng = np.random.default_rng(42)
    labels = rng.integers(3, size=(7, *spatial))
    labels[0] = labels[2:4] = ignored
    if spatial:
        labels[0].flat[0] = 2
    labels[1], labels[4], labels[5], labels[6] = 0, 2, 0, 2
    scores = rng.normal(size=(*labels.shape, 3))
    scores[1, ..., 0] += 4
    scores[6, ..., 0] += 4
    logits = np.moveaxis(scores, -1, axis)
    batches = [(Tensor(logits[i:i+2]), Tensor(labels[i:i+2], dtype=int)) for i in range(0, 7, 2)]
    valid = labels != ignored
    expected_acc = (scores.argmax(-1)[valid] == labels[valid]).mean()
    expected_f1 = f1_score(labels[valid], scores.argmax(-1)[valid], average="macro",
                           labels=range(3), zero_division=0)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=ignored)
    x, y = torch.tensor(np.moveaxis(scores, -1, 1)), torch.tensor(labels)
    expected_loss = criterion(x, y).item()

    def check_inputs(preds, targets):
        assert preds.shape == (len(targets), 3) and targets.shape == (len(targets),)
        assert len(targets) and not (targets.numpy() == ignored).any()
        return preds, targets

    loss = CrossEntropy(axis=axis, ignore_index=ignored, eps=0)
    metric = Metric(F1_score(), average="macro", transform=check_inputs)
    trainer = Trainer(_Scale(), SGD(0.1), loss, metrics={"f1": metric})
    if heads:
        trainer.deep_supervision = DeepSupervision()
        for weight in (0.25, 0.5):
            trainer.deep_supervision.add(AuxiliaryClassifier("scores", lambda z: z, loss, weight))
    factor = 1.75 if heads else 1
    trainer.gradient_options["accumulation_steps"] = 4
    expected = {"loss": expected_loss, "acc": expected_acc, "f1": expected_f1}
    tol = 2e-3 if backend.is_gpu() else 1e-12
    assert trainer.evaluate(batches) == pytest.approx((expected_loss, expected_acc), abs=tol)
    assert trainer.evaluate(batches, return_dict=True) == pytest.approx(expected, abs=tol)
    trainer.train(batches)
    expected["loss"] *= factor
    record = trainer.history.records[0]
    assert {k: record[k] for k in expected} == pytest.approx(expected, abs=tol)
    # Even the all-padding batch contributes one (zero) gradient to the group.
    scale = torch.tensor(1., dtype=x.dtype, requires_grad=True)
    for a, b in zip(x.split(2), y.split(2), strict=True):
        (factor * criterion(a * scale, b) / 4).backward()
    assert trainer.trained_steps == 1
    assert trainer.model.scale.data.item() == pytest.approx(1 - 0.1 * scale.grad.item(), abs=tol)


@pytest.mark.parametrize("spatial,axis", [((), 1), ((2, 2), 1), ((4,), -1)])
@pytest.mark.parametrize("ignored", [-100, 1])
def test_position_means(spatial, axis, ignored):
    _check_positions(spatial, axis, ignored)


def test_auxiliary_position_means():
    _check_positions((), 1, -100, heads=True)


@pytest.mark.gpu
@pytest.mark.parametrize("mixed", [False, True])
def test_gpu_position_means(gpu, mixed):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(mixed)
    _check_positions((4,), -1, 1)


def test_only_padding(capsys):
    trainer = Trainer(_Scale(), SGD(0.1), CrossEntropy(ignore_index=-100))
    batches = [(Tensor([[1., 2.]]), Tensor([-100], dtype=int))]
    trainer.train(batches, batches)
    assert trainer.trained_steps == 1
    assert trainer.model.scale.data.item() == 1
    assert 'acc: nan - loss: nan' in capsys.readouterr().out
    for key in ("loss", "acc", "val_loss", "val_acc"):
        assert np.isnan(trainer.history.records[0][key])


def test_class_last_without_padding():
    scores = Tensor(np.eye(3)[[[0, 1], [1, 2]]])
    labels = Tensor([[1, 1], [1, 2]], dtype=int)
    trainer = Trainer(_Scale(), SGD(0.1), CrossEntropy(axis=-1), metrics={"top1": TopKAccuracy(k=1)})
    result = trainer.evaluate([(scores, labels)], return_dict=True)
    assert result["acc"] == result["top1"] == 0.75


class _Decoder(Module):
    def __init__(self, vocab):
        super().__init__()
        self.net = Transformer(8, 2, vocab_size=vocab, padding_idx=0, max_len=8, n_dec_layers=1,
                               ff_dim=12, decoder_only=True)
        self.outputs = []

    def forward(self, ids):
        logits, _, _ = self.net(ids)
        self.outputs.append(logits.numpy().copy())
        return logits


@pytest.mark.parametrize("pad", [0, -100])
def test_padded_texts(pad):
    """Texts of different lengths: padding must not count, although each batch pads to its own length."""
    from lunarlearn.train.metrics import Perplexity

    vocab, rng = 6, np.random.default_rng(3)
    texts = [rng.integers(1, vocab, size=n) for n in (8, 3, 2, 5, 4)]
    batches = []
    for i in range(0, len(texts), 2):
        part = texts[i:i+2]
        ids = collate_pad_fields([{"ids": t[:-1]} for t in part], pad_id=0, keys=("ids",))["ids"]
        labels = collate_pad_fields([{"ids": t[1:]} for t in part], pad_id=pad, keys=("ids",))["ids"]
        batches.append((Tensor(ids, dtype=int), Tensor(labels, dtype=int)))
    model = _Decoder(vocab)
    model(batches[0][0])
    metrics = {"f1": Metric(F1_score(), average="macro"), "perplexity": Perplexity(eps=0)}
    trainer = Trainer(model, SGD(0.1), CrossEntropy(ignore_index=pad, eps=0), metrics=metrics)
    trainer.train(batches, batches)

    labels = np.concatenate([y.numpy().ravel() for _, y in batches])
    valid = labels != pad
    assert valid.sum() == sum(len(t) - 1 for t in texts)
    # Earlier outputs come from the initialization.
    for prefix, outputs in (("", model.outputs[-6:-3]), ("val_", model.outputs[-3:])):
        scores = np.concatenate([out.reshape(-1, vocab) for out in outputs])[valid]
        loss = torch.nn.functional.cross_entropy(torch.tensor(scores), torch.tensor(labels[valid])).item()
        expected = {
            "loss": loss,
            "acc": accuracy_score(labels[valid], scores.argmax(1)),
            "f1": f1_score(labels[valid], scores.argmax(1), average="macro", labels=range(vocab), zero_division=0),
            "perplexity": np.exp(loss),
        }
        record = trainer.history.records[0]
        assert {name: record[prefix + name] for name in expected} == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("attributes", [
    {"axis": None}, {"axis": (2, 3)}, {"axis": "mean"}, {"axis": False},
    {"ignore_index": None}, {"ignore_index": [1]}, {"ignore_index": True}, {"ignore_index": "background"},
])
def test_unrelated_loss_attributes(attributes):
    """Only integers are settings, and bool is not one, although True == 1. Targets may be arrays."""
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=(5, 3, 2, 2)), rng.integers(3, size=(5, 2, 2))
    criterion = CrossEntropy(axis=1, eps=0)

    def loss(preds, targets):
        return criterion(preds, targets)

    vars(loss).update(attributes)
    batches = [(Tensor(scores[i:i+2]), labels[i:i+2]) for i in range(0, 5, 2)]
    trainer = Trainer(_Scale(), SGD(0.1), loss, metrics={"micro": Metric(F1_score(), average="micro")})
    expected_loss = torch.nn.functional.cross_entropy(torch.tensor(scores), torch.tensor(labels)).item()
    expected_acc = (scores.argmax(1) == labels).mean()
    result = trainer.evaluate(batches, return_dict=True)
    assert result == pytest.approx({"loss": expected_loss, "acc": expected_acc, "micro": expected_acc})


@pytest.mark.xfail(strict=True, reason="K-916")
@pytest.mark.parametrize("ignored", [None, 255, pytest.param(255, marks=pytest.mark.gpu, id="gpu")])
def test_pixel_metrics(ignored, request):
    if request.node.get_closest_marker("gpu"):
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")

    labels = np.array([[[0, 0], [1, 0]], [[0, 1], [1, 1]], [[2, 1], [2, 2]],
                       [[1, 2], [0, 1]], [[2, 2], [0, 1]]], dtype=np.uint8)
    pred = np.array([[[0, 1], [1, 0]], [[0, 0], [1, 1]], [[0, 1], [2, 1]],
                     [[1, 0], [0, 0]], [[2, 1], [2, 2]]])
    if ignored is not None:
        labels[0, 0, 0] = labels[2:4] = ignored
    logits = np.eye(3)[pred].transpose(0, 3, 1, 2)
    batches = [(Tensor(logits[i:i+2]), Tensor(labels[i:i+2], dtype=np.uint8)) for i in range(0, 5, 2)]
    valid = labels != 255
    metrics, expected = {}, {}
    for metric, score in ((IoU, jaccard_score), (DiceCoefficient, f1_score)):
        for average in ("micro", "macro", "weighted"):
            key = f"{metric.__name__}_{average}"
            metrics[key] = Metric(metric(), average=average)
            expected[key] = score(labels[valid], pred[valid], labels=range(3), average=average, zero_division=0)

    trainer = Trainer(_Scale(), SGD(0.0), CrossEntropy(axis=1, ignore_index=ignored), metrics=metrics)
    trainer.train(batches, batches)
    record = trainer.history.records[0]
    for prefix in ("", "val_"):
        assert {k: record[prefix + k] for k in expected} == pytest.approx(expected, abs=1e-12)
    result = trainer.evaluate(batches, return_dict=True)
    assert {k: result[k] for k in expected} == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("ignored", [1, np.int64(1), pytest.param(np.array(1), marks=pytest.mark.xfail(strict=True, reason="K-917"))])
def test_ignore_index_history(ignored):
    scores = np.array([[3., 0.], [2., 0.], [0., 1.], [2., 0.]])
    labels = np.array([0, 1, 0, 0], dtype=np.int64)
    batches = [(Tensor(scores[i:i+2]), Tensor(labels[i:i+2], dtype=int)) for i in (0, 2)]
    trainer = Trainer(_Scale(), SGD(0.0), CrossEntropy(ignore_index=ignored, eps=0))
    trainer.train(batches)
    record = trainer.history.records[0]
    expected = torch.nn.functional.cross_entropy(torch.tensor(scores), torch.tensor(labels), ignore_index=1)
    assert record["loss"] == pytest.approx(expected.item(), abs=1e-12)
    assert record["acc"] == pytest.approx(2 / 3)


def test_unlabeled_pixels(capsys):
    """Label 255 of a uint8 mask, a batch without labels and what callbacks see for it."""
    rng = np.random.default_rng(5)
    scores, labels = rng.normal(size=(6, 3, 4, 4)), rng.integers(3, size=(6, 4, 4)).astype(np.uint8)
    labels[rng.random(labels.shape) < 0.3] = 255
    labels[2:4] = 255
    batches = [(Tensor(scores[i:i+2]), Tensor(labels[i:i+2], dtype=np.uint8)) for i in range(0, 6, 2)]
    trainer = Trainer(_Scale(), SGD(0.0), CrossEntropy(axis=1, ignore_index=255, eps=0),
                      metrics={"micro": Metric(F1_score(), average="micro")})
    seen = []
    trainer.register_hook("on_batch_end", lambda trainer, **logs: seen.append((logs["loss"], logs["acc"])))
    trainer.train(batches, batches)

    def reference(part):
        valid = labels[part] != 255
        loss = torch.nn.functional.cross_entropy(torch.tensor(scores[part]), torch.tensor(labels[part]).long(),
                                                 ignore_index=255).item()
        hits = (scores[part].argmax(1) == labels[part])[valid]
        return loss, hits.mean() if hits.size else np.nan

    np.testing.assert_allclose(seen, [reference(slice(i, i + 2)) for i in range(0, 6, 2)], rtol=1e-12)
    loss, acc = reference(slice(None))
    # The running mean after the last batch and the summary of the epoch.
    assert capsys.readouterr().out.count(f" acc: {acc:.4f} - loss: {loss:.4f}") == 2
    record = trainer.history.records[0]
    for prefix in ("", "val_"):
        assert [record[prefix + name] for name in ("loss", "acc", "micro")] == pytest.approx([loss, acc, acc])


def test_evaluate_empty_loader():
    trainer = Trainer(_Scale(), SGD(0.1), CrossEntropy(ignore_index=-100))
    with pytest.raises(ZeroDivisionError, match="nonempty"):
        trainer.evaluate([])
