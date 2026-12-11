"""Test each package as the first LunarLearn import.

The default test shares one subprocess with optional dependencies blocked.
The slow test starts a fresh process for each package in the real environment.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

# The package list follows docs/arch/00-inventory.md, with its supporting
# packages and the root package included. core.engine is scheduled for removal.
_PACKAGES = (
    "",
    "tokenizer",
    "nn",
    "nn.activations",
    "nn.deepsupervision",
    "nn.gans",
    "nn.inception",
    "nn.initializations",
    "nn.layers",
    "nn.loss",
    "nn.normalization",
    "nn.optim",
    "nn.optim.lr_finder",
    "nn.optim.optimizers",
    "nn.optim.schedulers",
    "nn.regularizers",
    "nn.resblocks",
    "nn.transformer",
    "nn.transformer.attention",
    "nn.transformer.utils",
    "amp",
    "core",
    "core.backend",
    "core.tensor",
    "data",
    "data.augmentation",
    "data.dataloader",
    "data.datasets",
    "data.synthetic",
    "ml",
    "ml.cluster",
    "ml.decomp",
    "ml.ensemble",
    "ml.linear",
    "ml.naive_bayes",
    "ml.neighbors",
    "ml.preprocessing",
    "ml.recommender",
    "ml.svm",
    "ml.tree",
    "quantization",
    "train",
    "train.callbacks",
    "train.finetuning",
    "train.freezemanager",
    "train.gradient_processor",
    "train.metrics",
    "train.models",
    "train.models.detection",
    "train.models.diffusion",
    "train.models.hybrid",
    "train.models.nlp",
    "train.models.segmentation",
    "train.models.vision",
    "train.scheduler_manager",
    "train.scripts",
    "train.utils",
    "utils",
    "utils.bar",
    "utils.loggers",
)
_BLOCKED: dict[str, tuple[str, ...]] = {
    "K-049": (
        "nn",
        "nn.activations",
        "nn.deepsupervision",
        "nn.gans",
        "nn.inception",
        "nn.initializations",
        "nn.layers",
        "nn.loss",
        "nn.normalization",
        "nn.optim",
        "nn.optim.lr_finder",
        "nn.optim.optimizers",
        "nn.optim.schedulers",
        "nn.regularizers",
        "nn.resblocks",
        "nn.transformer",
        "nn.transformer.attention",
        "nn.transformer.utils",
        "amp",
        "core",
        "core.backend",
        "core.tensor",
        "data",
        "data.augmentation",
        "data.dataloader",
        "data.datasets",
        "data.synthetic",
        "ml",
        "ml.cluster",
        "ml.decomp",
        "ml.ensemble",
        "ml.linear",
        "ml.naive_bayes",
        "ml.neighbors",
        "ml.preprocessing",
        "ml.recommender",
        "ml.svm",
        "ml.tree",
        "quantization",
        "train",
        "train.callbacks",
        "train.finetuning",
        "train.freezemanager",
        "train.gradient_processor",
        "train.metrics",
        "train.models",
        "train.models.detection",
        "train.models.diffusion",
        "train.models.hybrid",
        "train.models.nlp",
        "train.models.segmentation",
        "train.models.vision",
        "train.scheduler_manager",
        "train.scripts",
        "train.utils",
        "utils",
        "utils.bar",
        "utils.loggers",
    ),
}
_KNOWN_ERRORS: dict[str, str | tuple[str, ...]] = {
    "K-049": (
        "ImportError: cannot import name 'Tensor' from partially initialized module 'lunarlearn.core'",
        "ImportError: cannot import name 'dispatch_amp' from partially initialized module 'lunarlearn.amp'",
    ),
}

_REPORT_PREFIX = "LUNARLEARN_IMPORT_REPORT="
_PROBE = r"""
import importlib
import json
import sys
import traceback

blocked = {
    "cupy", "cupyx", "matplotlib", "graphviz", "regex", "scipy", "PIL",
    "nltk", "torch", "sklearn",
}


class BlockDependencies:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


prefix, *packages = sys.argv[1:]
sys.meta_path.insert(0, BlockDependencies())
report = {}
for package in packages:
    # Keep external dependencies cached while resetting LunarLearn's import order.
    for name in tuple(sys.modules):
        if name == "lunarlearn" or name.startswith("lunarlearn."):
            del sys.modules[name]
    try:
        importlib.import_module(package)
    except BaseException as exc:
        last_line = traceback.format_exception_only(exc)[-1].strip()
        report[package] = (last_line, traceback.format_exc())
    else:
        report[package] = (None, "")
print(prefix + json.dumps(report))
"""


class _KnownImportFailure(AssertionError):
    """A subprocess failed with the error recorded for its current blocker."""


_ISSUE_BY_SUFFIX = {suffix: issue for issue, suffixes in _BLOCKED.items() for suffix in suffixes}
_CASES = []
for _suffix in _PACKAGES:
    _package = f"lunarlearn.{_suffix}" if _suffix else "lunarlearn"
    _issue = _ISSUE_BY_SUFFIX.get(_suffix)
    _marks = (
        pytest.mark.xfail(strict=True, reason=_issue, raises=_KnownImportFailure) if _issue else ()
    )
    _CASES.append(pytest.param(_package, _issue, id=_package, marks=_marks))


def _check(package, issue, last_line, details):
    if last_line is None:
        return
    message = f"import {package} failed\n{details}"
    if issue and last_line.startswith(_KNOWN_ERRORS[issue]):
        raise _KnownImportFailure(message)
    pytest.fail(message)


@pytest.fixture(scope="module")
def import_report():
    """Run all import probes in one subprocess and return their results."""
    packages = [case.values[0] for case in _CASES]
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, _REPORT_PREFIX, *packages],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if line.startswith(_REPORT_PREFIX):
                return json.loads(line.removeprefix(_REPORT_PREFIX))
    pytest.fail(
        f"Import probe exited with code {result.returncode} without a report\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.parametrize(("package", "issue"), _CASES)
def test_package_import(package, issue, import_report):
    """Import a package with optional and test-only dependencies blocked."""
    last_line, details = import_report[package]
    _check(package, issue, last_line, details)


@pytest.mark.slow
@pytest.mark.parametrize(("package", "issue"), _CASES)
def test_package_import_fresh_process(package, issue):
    """Import a package in a fresh Python process with installed dependencies."""
    result = subprocess.run(
        [sys.executable, "-c", f"import {package}"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
        check=False,
    )
    if result.returncode:
        details = (
            f"Process exited with code {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        error_lines = result.stderr.rstrip().splitlines()
        _check(package, issue, error_lines[-1] if error_lines else "", details)
