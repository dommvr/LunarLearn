"""Fixtures of the augmentation tests: the active device and predictable random numbers."""

from pathlib import Path

import numpy as np
import pytest

from tests.data.dataloader.conftest import device  # noqa: F401


def pytest_collection_modifyitems(items):
    """Mark the tests from known_failures.txt with the number of their problem (docs/STATUS.md)."""
    lines = Path(__file__).with_name("known_failures.txt").read_text(encoding="ascii").splitlines()
    problems = {test: number for number, test in (line.split(" ", 1) for line in lines)}
    folder = "tests/data/augmentation/"
    for item in items:
        if item.nodeid.startswith(folder):
            test = item.nodeid.removeprefix(folder)
            # An entry without parameters stands for all of them.
            number = problems.get(test) or problems.get(test.partition("[")[0])
            if number:
                item.add_marker(pytest.mark.xfail(strict=True, reason=number))


@pytest.fixture
def draws(monkeypatch):
    """
    Return a function that fixes every parameter drawn from np.random.

    draws(f) moves each draw to the fraction f of its range: draws(0) gives the lower end and
    draws(1) the upper end. A test can then compute the expected image from the arguments of
    the transform, whatever the order of its draws. np.random.normal, beta and permutation
    stay random.
    """

    def fix(fraction):
        def filled(value, size, dtype=None):
            return value if size is None else np.full(size, value, dtype=dtype)

        def uniform(low=0.0, high=1.0, size=None):
            return filled(low + (high - low) * fraction, size)

        def unit(size=None):
            # rand() is always below 1.
            return filled(min(fraction, 1 - 2.0**-53), size)

        def randint(low, high=None, size=None, dtype=int):
            low, high = (0, low) if high is None else (low, high)
            return filled(min(low + int(fraction * (high - low)), high - 1), size, dtype)

        monkeypatch.setattr(np.random, "uniform", uniform)
        monkeypatch.setattr(np.random, "randint", randint)
        monkeypatch.setattr(np.random, "rand", lambda *shape: unit(shape or None))
        for name in ("random", "random_sample"):
            monkeypatch.setattr(np.random, name, unit)

    return fix
