"""State file compatibility, atomic replacement and training continuation."""

import json

import numpy as np
import pytest

import lunarlearn
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, Dense, Dropout, GlobalAveragePool2D
from lunarlearn.nn.normalization import WeightNorm
from lunarlearn.nn.optim.optimizers import Adam, Ranger21, Shampoo
from tests.nn.optim.test_optimizer_state import _assert_tree, _model, _to_cpu, _train


def _equal(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _equal(a, b)
    else:
        if isinstance(expected, (np.ndarray, np.generic)):
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
        np.testing.assert_equal(actual, expected)


def test_tree(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    types = (np.float16, np.float32, np.float64, np.complex64, np.complex128, np.int32, np.int64, np.bool_)
    state = {
        "model": {"0.W": {"master_data": np.array([1 + 2j], dtype=np.complex64)}},
        "arrays": [np.array([0, 1], dtype=t) for t in types],
        "scalars": [t(1) for t in types],
        "values": (None, {}, [], "Adam", True, 7, 0.25, 2 - 3j, float("nan"), float("inf")),
        "preconds": [np.eye(2), np.eye(3)],
        "zero": np.array(3.0),
    }
    savez = np.savez

    def checked_savez(*args, **kwargs):
        assert kwargs["allow_pickle"] is False
        return savez(*args, **kwargs)

    monkeypatch.setattr(np, "savez", checked_savez)
    lunarlearn.save(state, path)
    assert list(tmp_path.iterdir()) == [path]
    with np.load(path, allow_pickle=False) as archive:
        assert "model.0.W.master_data" in archive.files
        assert "preconds.1" in archive.files
        for key in archive.files:
            assert not archive[key].dtype.hasobject
        metadata = archive["__lunarlearn__"]
        assert metadata.shape == () and metadata.dtype.kind == "U"
        assert json.loads(metadata.item())["format"] == "lunarlearn-state"
        assert json.loads(metadata.item())["version"] == 1
    _equal(lunarlearn.load(path), state)


def test_array_names(tmp_path):
    path = tmp_path / "state.npz"
    state = {key: np.array(i) for i, key in enumerate(
        ["a.b", "a.b.npy", "a/b", "file", "__lunarlearn__", "allow_pickle", "x y"]
    )}
    state["a"] = {"b": np.array(99)}
    lunarlearn.save(state, path)
    with np.load(path, allow_pickle=False) as archive:
        assert "a.b" in archive.files
        assert "a/b" not in archive.files
        assert len(archive.files) == 9
        assert any(key.startswith("#") for key in archive.files)
    _equal(lunarlearn.load(path), state)


@pytest.mark.parametrize("bad", [
    lambda: {Parameter([1.]): {}},
    lambda: np.array([None], dtype=object),
    lambda: (lambda: None),
    lambda: {"__complex__": [1, 2]},
    lambda: {"__array__": "x", "scalar": True},
    lambda: {"__tuple__": []},
])
def test_bad_leaf(lunar, tmp_path, bad):
    with pytest.raises((TypeError, ValueError), match=r"optimizer\.state"):
        lunarlearn.save({"optimizer": {"state": bad()}}, tmp_path / "invalid")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["__lunarlearn__", "format", "version", "missing"])
def test_invalid_archive(tmp_path, field):
    path = tmp_path / "state.npz"
    metadata = {"format": "lunarlearn-state", "version": 1, "tree": {"x": {"__array__": "missing"}}}
    if field in metadata:
        metadata[field] = 2
    entries = {} if field == "__lunarlearn__" else {"__lunarlearn__": json.dumps(metadata)}
    np.savez(path, **entries)
    with pytest.raises(ValueError, match=field):
        lunarlearn.load(path)


def test_atomic_replace(tmp_path, monkeypatch):
    path = tmp_path / "latest"
    path.write_bytes(b"old")

    def fail(file, **kwargs):
        file.write(b"incomplete")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez", fail)
        with pytest.raises(OSError, match="disk full"):
            lunarlearn.save({}, path)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    lunarlearn.save({"epoch": 4}, path)
    assert lunarlearn.load(path) == {"epoch": 4}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("cnn", [True, False], ids=["cnn", "weightnorm"])
def test_model_eval(lunar, tmp_path, cnn):
    def build():
        if cnn:
            return Sequential(Conv2D(3, 3), BatchNorm2D(), Dropout(0.7), GlobalAveragePool2D())
        return Dense(3).set_param("W", normalization=WeightNorm)

    shape = (2, 2, 5, 5) if cnn else (4, 5)
    x = Tensor(np.random.randn(*shape))
    model = build()
    model(x)
    if not cnn:
        model.W.normalization.g.data[...] *= 1.7
    model.eval()
    expected = model(x).data
    path = tmp_path / "model.npz"
    lunarlearn.save(model, path)
    restored = build()
    saved = lunarlearn.load(path)
    _equal(saved, model.state_dict())
    restored.load_state_dict(saved)
    # Sequential stores its children's modes, not a separate container flag.
    if cnn:
        assert not restored.get_submodule("1").training
        assert not restored.get_submodule("2").training
    restored.eval()
    assert not restored.training
    np.testing.assert_array_equal(restored(x).data, expected)


@pytest.mark.parametrize("factory,kwargs", [
    (Adam, {}), (Shampoo, {"update_freq": 2, "epsilon": 0.02}), (Ranger21, {"k": 3, "use_ema": True}),
])
def test_optimizer_resume(lunar, tmp_path, factory, kwargs):
    model, opt = _model(), factory(**kwargs)
    _train(model, opt, 3)
    path = tmp_path / "training.npz"
    lunarlearn.save({"model": model.state_dict(), "optimizer": opt.state_dict(model)}, path)
    _train(model, opt, 3)
    state = lunarlearn.load(path)
    restored, resumed = _model(seed=171), factory(**kwargs)
    restored.load_state_dict(state["model"])
    assert state["optimizer"]["state"].keys() == dict(restored.named_parameters()).keys()
    resumed.load_state_dict(state["optimizer"], restored)
    _train(restored, resumed, 3)
    _assert_tree(restored.state_dict(), model.state_dict())
    _assert_tree(resumed.state_dict(restored), opt.state_dict(model))


@pytest.mark.gpu
@pytest.mark.parametrize("destination", ["cpu", "gpu"])
def test_device_transfer(lunar, gpu, tmp_path, destination):
    if destination == "cpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    model, opt = _model(), Adam()
    _train(model, opt, 2)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(model)}
    path = tmp_path / "training.npz"
    lunarlearn.save(state, path)
    saved = lunarlearn.load(path)
    expected = _to_cpu(state, gpu)
    _equal(saved, expected)
    if destination == "cpu":
        backend.use_cpu()
    else:
        backend.use_gpu(warmup=False)
    restored, resumed = _model(seed=171), Adam()
    restored.load_state_dict(saved["model"])
    resumed.load_state_dict(saved["optimizer"], restored)
    _assert_tree(restored.state_dict(), expected["model"], exact=False)
    _assert_tree(resumed.state_dict(restored), expected["optimizer"], exact=False)
    for name, param in restored.named_parameters():
        assert backend.device_of(param.data) == destination
        np.testing.assert_array_equal(_to_cpu(param.data, gpu), _to_cpu(dict(model.named_parameters())[name].data, gpu))


# Added in review F4.3-C, session 3 (D-076).
def test_load_rejects_pickled_entries(tmp_path):
    path = tmp_path / "pickled.npz"
    metadata = {"format": "lunarlearn-state", "version": 1, "tree": {"x": {"__array__": "x"}}}
    # np.savez pickles object arrays by default, as a foreign or edited file could.
    np.savez(path, __lunarlearn__=json.dumps(metadata), x=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        lunarlearn.load(path)
