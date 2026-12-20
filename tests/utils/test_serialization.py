import json

import numpy as np
import pytest

from lunarlearn.amp.loss_scaler import DynamicLossScaler
from lunarlearn.utils.loggers.history import History
from lunarlearn.utils.serialization import (
    deserialize_value,
    load_from_config,
    object_from_config,
    serialize_value,
)


def _through_json(value):
    return json.loads(json.dumps(value))


def test_value_round_trip_preserves_nested_data_and_named_callable():
    value = {"values": (np.float32(0.5), np.array([1, 2]), abs)}

    encoded = _through_json(serialize_value(value))

    assert encoded == {
        "values": [0.5, [1, 2], {"__callable__": True, "module": "builtins", "name": "abs"}]
    }
    assert deserialize_value(encoded) == {"values": [0.5, [1, 2], abs]}


def test_load_from_config_can_reuse_nested_configuration():
    config = {
        "module": "builtins",
        "class": "dict",
        "params": {
            "one": {"module": "builtins", "class": "set"},
            "many": [{"module": "builtins", "class": "set"}, 2],
        },
    }
    decoded = _through_json(config)

    assert load_from_config(decoded) == {"one": set(), "many": [set(), 2]}
    assert decoded == config
    assert load_from_config(decoded) == {"one": set(), "many": [set(), 2]}


def test_object_from_config_merges_constructor_arguments():
    config = _through_json({
        "module": "builtins",
        "class": "dict",
        "params": {"initial": 1, "extra_wins": 1, "override": 1},
        "extra": {"extra_wins": 2, "override": 2},
    })

    assert object_from_config(config, override=3) == {"initial": 1, "extra_wins": 2, "override": 3}
    assert object_from_config(None) is None


def test_history_config_round_trip_preserves_records():
    history = History()
    history.add(loss=np.float32(0.25), counts=np.array([1, 2]))
    history.add(loss=0.125, counts=[2, 3])

    restored = object_from_config(_through_json(history.get_config()))

    assert isinstance(restored, History)
    assert restored.records == [{"loss": 0.25, "counts": [1, 2]}, {"loss": 0.125, "counts": [2, 3]}]


def test_scaler_config_round_trip_preserves_state():
    scaler = DynamicLossScaler(init_scale=32, scale_factor=4, min_scale=2, max_scale=128, step=3)
    scaler.good_steps = 2

    restored = object_from_config(_through_json(scaler.get_config()))

    assert isinstance(restored, DynamicLossScaler)
    assert (restored.scale, restored.temp_scale, restored.good_steps) == (32, 32, 2)
    assert (restored.scale_factor, restored.min_scale, restored.max_scale, restored.step) == (4, 2, 128, 3)


def test_nested_numpy_scalars():
    values = [np.float32(0.125), np.int64(45), np.bool_(True)]
    result = deserialize_value(_through_json(serialize_value({"items": [values]})))
    assert result == {"items": [[0.125, 45, True]]}
    assert [type(x) for x in result["items"][0]] == [float, int, bool]


@pytest.mark.parametrize("value", [1 - 2j, np.complex64(-4 + 0.5j)])
@pytest.mark.xfail(strict=True, reason="K-234")
def test_complex_scalar(value):
    assert deserialize_value(_through_json(serialize_value(value))) == value


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.xfail(strict=True, reason="K-234")
def test_complex_array(lunar, request, device):
    xp = np
    if device == "gpu":
        xp = request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    values = [[1 + 2j, -3j], [4.5, 5 - 1j]]
    data = [{"weights": xp.asarray(values, dtype=xp.complex64)}]
    assert deserialize_value(_through_json(serialize_value(data))) == [{"weights": values}]
