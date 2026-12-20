"""Read exported epochs independently with the standard library."""

import csv
import json
import sys
from unittest.mock import Mock, call

import numpy as np
import pytest

from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from lunarlearn.utils.loggers import History


@pytest.mark.parametrize(
    "extension,device",
    [
        ("csv", "cpu"),
        pytest.param(
            "json", "cpu"
        ),
        pytest.param("csv", "gpu", marks=pytest.mark.gpu),
        pytest.param("json", "gpu", marks=pytest.mark.gpu),
    ],
)
def test_history_epochs(lunar, request, tmp_path, device, extension):
    if device == "gpu":
        xp = request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    else:
        xp = np
    history = History()
    history.add(loss=xp.asarray([1.5], dtype=xp.float32).mean(), val=None)
    history.add(loss=xp.asarray(0.25), val=xp.asarray(0.5))
    assert history.to_dict() == {"loss": [1.5, 0.25], "val": [None, 0.5]}
    path = tmp_path / f"epochs.{extension}"
    if extension == "json":
        history.to_json(path)
        assert json.loads(path.read_text()) == [
            {"loss": 1.5, "val": None},
            {"loss": 0.25, "val": 0.5},
        ]
    else:
        history.to_csv(path)
        with path.open(newline="") as stream:
            assert list(csv.DictReader(stream)) == [
                {"loss": "1.5", "val": ""},
                {"loss": "0.25", "val": "0.5"},
            ]


@pytest.mark.xfail(strict=True, reason="K-588")
def test_csv_new_columns(tmp_path):
    history = History()
    history.add(loss=1, lr=0.1)
    history.add(loss=0.5, val_loss=0.7)
    history.add(scale=16, loss=0)
    path = tmp_path / "epochs.csv"
    history.to_csv(path)
    with path.open(newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["loss", "lr", "val_loss", "scale"],
            ["1", "0.1", "", ""],
            ["0.5", "", "0.7", ""],
            ["0", "", "", "16"],
        ]


@pytest.mark.parametrize("fmt", ["json", "csv"])
@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.xfail(strict=True, reason="K-596")
def test_read_history(lunar, tmp_path, fmt, trained):
    if trained:
        loader = DataLoader(ArrayDataset(np.eye(2), np.arange(2)), batch_size=2, shuffle=False)
        trainer = Trainer(Sequential(Dense(2)), SGD(), CrossEntropy())
        trainer.train(loader, train_amp=False)
        trainer.train(loader, loader, epochs=2, train_amp=False, eval_amp=False)
        history = trainer.history
        assert history.records[0]["val_loss"] is None
        assert history.records[1]["val_loss"] is not None
    else:
        history = History()
        history.add(epoch=1, loss=0.5, val_loss=None)
        history.add(epoch=2, loss=0, val_loss=0.25)

    config = history.get_config()
    assert History.from_config(config).records == history.records
    path = tmp_path / f"history.{fmt}"
    getattr(history, f"to_{fmt}")(path)
    restored = getattr(History, f"from_{fmt}")(path)
    assert restored.records == history.records
    assert all(isinstance(row["epoch"], float) for row in restored.records)
    assert restored.get_config() == config


def test_plot_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="pip install matplotlib"):
        History().plot()


def test_plot_selected_metrics(monkeypatch, tmp_path):
    plt = Mock()
    monkeypatch.setitem(sys.modules, "matplotlib", Mock(pyplot=plt))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    history = History()
    history.add(loss=2, lr=0.25, acc=0.5)
    history.add(loss=1, lr=0.1, acc=0.75)
    path = tmp_path / "metrics.png"
    history.plot(("acc", "missing", "loss"), save=path)
    assert plt.plot.call_args_list == [call([0.5, 0.75], label="acc"), call([2, 1], label="loss")]
    plt.savefig.assert_called_once()
    assert plt.savefig.call_args.args[0] == path
    plt.show.assert_not_called()


@pytest.mark.xfail(strict=True, reason="K-598")
def test_plot_missing_values(monkeypatch):
    plt = Mock()
    monkeypatch.setitem(sys.modules, "matplotlib", Mock(pyplot=plt))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    history = History()
    history.add(val_loss=None, empty=None)
    history.add(val_loss=0.25, empty=None)
    history.plot(("empty", "val_loss"))
    plt.plot.assert_called_once()
    assert plt.plot.call_args.kwargs["label"] == "val_loss"
    values = plt.plot.call_args.args[0]
    assert len(values) == 2 and values[1] == 0.25
    assert values[0] is None or np.isnan(values[0])
