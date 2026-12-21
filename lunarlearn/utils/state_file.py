"""Store a state tree as JSON and named NumPy arrays in one uncompressed archive."""

import json
import os

import numpy as np


_METADATA = "__lunarlearn__"
_FORMAT = "lunarlearn-state"
_TAGS = {"__array__", "__tuple__", "__complex__"}


# ==================== Encoding ====================

def _array_name(path, arrays):
    # Avoid collisions with metadata, savez arguments and ambiguous dotted paths.
    if (path and path.isascii() and all(c.isalnum() or c in "_.-" for c in path)
            and path not in arrays and path not in {_METADATA, "file", "allow_pickle"}):
        return path
    return f"#{len(arrays)}"


def _encode(value, path, arrays):
    import lunarlearn.core.backend.backend as backend

    # NumPy scalars can also be Python numbers. Tag them first to retain dtype.
    scalar = isinstance(value, np.generic)
    if scalar or backend.is_array(value):
        array = np.asarray(value) if scalar else backend.to_device(value, "cpu")
        if array.dtype.hasobject:
            raise TypeError(f"Object arrays cannot be saved at '{path}'")
        name = _array_name(path, arrays)
        arrays[name] = array
        # The JSON tree references the array by name, independently of its shape.
        return {"__array__": name, "scalar": True} if scalar else {"__array__": name}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, complex):
        # JSON has no complex number type.
        return {"__complex__": [value.real, value.imag]}
    if isinstance(value, (tuple, list)):
        items = [_encode(item, f"{path}.{i}", arrays) for i, item in enumerate(value)]
        # Distinguish tuples from ordinary JSON lists.
        return {"__tuple__": items} if isinstance(value, tuple) else items
    if isinstance(value, dict):
        if (len(value) == 1 and _TAGS.intersection(value)) or value.keys() == {"__array__", "scalar"}:
            raise ValueError(f"Reserved state tag at '{path or '<root>'}': {list(value)}")
        tree = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Expected a string key at '{path or '<root>'}', got {type(key).__name__}")
            tree[key] = _encode(item, f"{path}.{key}" if path else key, arrays)
        return tree
    raise TypeError(f"Unsupported state value at '{path}': {type(value).__name__}")


# ==================== Saving ====================

def save(obj, path) -> None:
    """Atomically save a state dictionary as a single pickle-free NPZ file.

    Args:
        obj (dict or object): A string-keyed state tree or an object with a
            no-argument state_dict(). Leaves may be scalars, strings, None or
            non-object arrays of any shape. Lists and tuples retain their type.
        path (str or os.PathLike): Exact file name, with no suffix added.

    Raises:
        TypeError: Unsupported value, key or object dtype.
        ValueError: A dictionary collides with a reserved JSON tag.
        OSError: The temporary file could not be written or replaced.

    Example:
        lunarlearn.save(optimizer.state_dict(model), "optimizer.npz")
    """
    from tempfile import NamedTemporaryFile

    state = obj.state_dict() if hasattr(obj, "state_dict") else obj
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state dictionary, got {type(state).__name__}")
    arrays = {}
    tree = _encode(state, "", arrays)
    arrays[_METADATA] = np.array(json.dumps({"format": _FORMAT, "version": 1, "tree": tree}))

    # Close before replacement on Windows. The same directory keeps the rename atomic.
    temp = NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(path)), delete=False)
    try:
        with temp:
            np.savez(temp, allow_pickle=False, **arrays)
        os.replace(temp.name, path)
    except BaseException:
        os.unlink(temp.name)
        raise


# ==================== Loading ====================

def _decode(value, archive):
    if isinstance(value, list):
        return [_decode(item, archive) for item in value]
    if not isinstance(value, dict):
        return value
    if value.keys() in ({"__array__"}, {"__array__", "scalar"}):
        name = value["__array__"]
        if not isinstance(name, str) or name not in archive.files:
            raise ValueError(f"Missing array entry '{name}'")
        # Prefer the exact ZIP member: "x.npy" can also be the key of a second array.
        array = archive[name + ".npy"]
        return array[()] if value.get("scalar") else array
    if value.keys() == {"__tuple__"}:
        return tuple(_decode(item, archive) for item in value["__tuple__"])
    if value.keys() == {"__complex__"}:
        return complex(*value["__complex__"])
    return {key: _decode(item, archive) for key, item in value.items()}


def load(path) -> dict:
    """Read a state tree on CPU without loading pickled objects.

    Args:
        path (str or os.PathLike): File produced by save().

    Returns:
        dict: State with NumPy arrays in their original shapes and dtypes.
            The receiving object's load_state_dict selects the target device.

    Raises:
        ValueError: Missing metadata, unsupported format or version, or missing array.
        OSError: The file could not be opened.

    Example:
        model.load_state_dict(lunarlearn.load("model.npz"))
    """
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(f"Expected an NPZ archive with '{_METADATA}'")
    with loaded as archive:
        if _METADATA not in archive.files:
            raise ValueError(f"Missing metadata entry '{_METADATA}'")
        metadata = json.loads(archive[_METADATA].item())
        if not isinstance(metadata, dict) or metadata.get("format") != _FORMAT:
            raise ValueError("Invalid LunarLearn state format")
        if metadata.get("version") != 1:
            raise ValueError(f"Unsupported state version: {metadata.get('version')}")
        state = _decode(metadata.get("tree"), archive)
        if not isinstance(state, dict):
            raise ValueError("Expected a dictionary in the state tree")
        return state
