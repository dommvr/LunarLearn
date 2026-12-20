"""Convert values and object configurations to and from JSON-friendly forms."""

from importlib import import_module

import numpy as np

import lunarlearn.core.backend.backend as backend


def serialize_value(val):
    """Convert a value to JSON data.

    Args:
        val (object): A scalar, array, sequence, string-keyed dictionary, or callable.

    Returns:
        object: Arrays and tuples become lists. Complex numbers use a
            __complex__ tag with real and imaginary parts. Named callables
            are stored by module and name. Unsupported values become strings.
    """
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, complex):
        return {"__complex__": [val.real, val.imag]}
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    if isinstance(val, dict):
        return {key: serialize_value(value) for key, value in val.items()}
    if isinstance(val, (list, tuple)):
        return [serialize_value(value) for value in val]
    if backend.is_array(val):
        return serialize_value(val.tolist())
    if callable(val):
        return {"__callable__": True, "module": val.__module__, "name": val.__name__}
    return str(val)


def deserialize_value(val):
    """Restore complex numbers and named callables from trusted JSON data, including nested values.

    Args:
        val (object): A decoded JSON value.

    Returns:
        object: The resolved callables and remaining JSON values. Arrays and
            tuples serialized as lists stay lists.

    Raises:
        ImportError: The stored module cannot be imported.
        AttributeError: The named callable is missing from the module.
    """
    if isinstance(val, dict):
        if val.keys() == {"__complex__"}:
            return complex(*val["__complex__"])
        if val.get("__callable__"):
            return getattr(import_module(val["module"]), val["name"])
        return {key: deserialize_value(value) for key, value in val.items()}
    if isinstance(val, list):
        return [deserialize_value(value) for value in val]
    return val


def load_from_config(config):
    """Construct an object from a trusted configuration without changing it.

    Args:
        config (dict): A module name and class name under ``module`` and
            ``class``, plus optional constructor ``params``. Parameters may
            contain nested object configurations, directly or in lists.

    Returns:
        object: The constructed instance.

    Raises:
        KeyError: A required configuration key is missing.
        ImportError: The stored module cannot be imported.
        AttributeError: The stored class is missing from the module.
        TypeError: The constructor does not accept the stored parameters.
    """
    cls = getattr(import_module(config["module"]), config["class"])
    params = config.get("params", {}).copy()

    for key, val in params.items():
        if isinstance(val, dict) and "module" in val and "class" in val:
            params[key] = load_from_config(val)
        elif isinstance(val, list):
            params[key] = [
                load_from_config(value)
                if isinstance(value, dict) and "module" in value and "class" in value
                else deserialize_value(value)
                for value in val
            ]
        else:
            params[key] = deserialize_value(val)

    return cls(**params)


def object_from_config(config, **kwargs):
    """Restore an object from a trusted configuration using its loading hook.

    Args:
        config (dict or None): A ``module`` and ``class``, with optional
            ``params`` and ``extra`` mappings. A class with ``from_config``
            receives the configuration as supplied.
        **kwargs: Arguments passed to the hook or used to override constructor
            arguments. For constructors, ``extra`` takes precedence over ``params``.

    Returns:
        object or None: The restored instance, or None for a None configuration.

    Raises:
        KeyError: A required configuration key is missing.
        ImportError: The stored module cannot be imported.
        AttributeError: The stored class is missing from the module.
        TypeError: The loader does not accept the supplied arguments.
    """
    if config is None:
        return None

    cls = getattr(import_module(config["module"]), config["class"])
    if hasattr(cls, "from_config"):
        return cls.from_config(config, **kwargs)

    init_args = {**config.get("params", {}), **config.get("extra", {}), **kwargs}
    return cls(**init_args)
