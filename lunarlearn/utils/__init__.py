from . import bar
from . import state_file

__all__ = [
    "bar",
    "loggers",
    "state_file",
]


def __getattr__(name):
    """Delay importing the gradient logger and its backend until first use."""
    if name == "loggers":
        from importlib import import_module

        return import_module(".loggers", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
