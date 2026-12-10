"""Import each LunarLearn package in a fresh Python process."""

import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

# The package list follows docs/arch/00-inventory.md, with its supporting
# packages and the root package included. core.engine is scheduled for removal.
_IMPORTABLE = ("lunarlearn", "lunarlearn.tokenizer")
_K001_PACKAGES = (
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
)
_K002_PACKAGES = (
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
_KNOWN_ERRORS = {
    "K-001": "ModuleNotFoundError: No module named 'ops'",
    "K-002": "ImportError: cannot import name 'Module' from partially initialized module 'lunarlearn.nn'",
}


class _KnownImportFailure(AssertionError):
    """A subprocess failed with the error recorded for its current blocker."""


_CASES = [pytest.param(package, None, id=package) for package in _IMPORTABLE] + [
    pytest.param(
        f"lunarlearn.{suffix}",
        issue,
        id=f"lunarlearn.{suffix}",
        marks=pytest.mark.xfail(strict=True, reason=issue, raises=_KnownImportFailure),
    )
    for issue, suffixes in (("K-001", _K001_PACKAGES), ("K-002", _K002_PACKAGES))
    for suffix in suffixes
]


@pytest.mark.parametrize(("package", "issue"), _CASES)
def test_package_import(package, issue):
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
        message = (
            f"import {package} exited with code {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        error_lines = result.stderr.rstrip().splitlines()
        if issue and error_lines and error_lines[-1].startswith(_KNOWN_ERRORS[issue]):
            raise _KnownImportFailure(message)
        pytest.fail(message)
