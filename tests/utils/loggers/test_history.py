"""Read exported epochs independently with the standard library."""

import csv
import json

import numpy as np
import pytest

from lunarlearn.utils.loggers import History


@pytest.mark.parametrize(
    "extension,device",
    [
        ("csv", "cpu"),
        pytest.param(
            "json", "cpu", marks=pytest.mark.xfail(strict=True, reason="K-340")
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
