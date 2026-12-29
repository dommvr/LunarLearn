"""Exercise change detection and test selection without importing the fake project."""

import subprocess
import sys

import pytest

from scripts import affected, check, devtools


def write(root, path, source=""):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    return target


def commit(root):
    for args in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "test"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


LEAF = "lunarlearn/pkg/inner/leaf.py"
TEST = "tests/unit/test_use.py"
ROOT = "tests/test_imports.py"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(devtools, "REPO", tmp_path)
    write(tmp_path, LEAF, "class Value: pass")
    write(tmp_path, "lunarlearn/pkg/inner/__init__.py", "from .leaf import Value as Local")
    write(tmp_path, "lunarlearn/pkg/__init__.py", "from .inner import Local as Public")
    write(tmp_path, "lunarlearn/__init__.py")
    write(tmp_path, "tests/unit/__init__.py")
    write(tmp_path, ROOT, "def test_root(): pass")
    for i in range(9):
        write(tmp_path, f"tests/unit/test_other{i}.py", "def test_other(): pass")
    return tmp_path


@pytest.mark.parametrize("source", [
    "from lunarlearn.pkg import Public as Value",
    "from lunarlearn.pkg.inner import Local",
    "def run():\n    from lunarlearn.pkg.inner.leaf import Value",
    "from lunarlearn.pkg import *",
    "import lunarlearn.pkg as p\nx = p.Public",
    "import lunarlearn.pkg\nx = lunarlearn.pkg.Public",
    "from .helper import wrapped",
    "from lunarlearn.bridge import wrapped",
], ids=["alias", "one-level", "function", "star", "package-as", "package", "helper", "transitive"])
def test_imports(tree, source):
    write(tree, TEST, source)
    write(tree, "tests/unit/helper.py", "from lunarlearn.bridge import wrapped")
    write(tree, "lunarlearn/bridge.py", "from .pkg.inner.leaf import Value as wrapped")
    assert affected.select({LEAF}) == ({ROOT, TEST}, 11, None)
    assert affected.select({"lunarlearn/pkg/__init__.py"})[0] == {ROOT, TEST}


def test_named_export_does_not_pull_in_siblings(tree):
    write(tree, TEST, "from lunarlearn.pkg import Public")
    sibling = "lunarlearn/pkg/other.py"
    write(tree, sibling, "Other = 1")
    with (tree / "lunarlearn/pkg/__init__.py").open("a") as stream:
        stream.write("\nfrom .other import Other")
    assert affected.select({sibling})[0] == {ROOT}


def test_cycle(tree):
    write(tree, TEST, "import lunarlearn.a")
    write(tree, "lunarlearn/a.py", "import lunarlearn.b")
    write(tree, "lunarlearn/b.py", "import lunarlearn.a\nfrom .pkg import Public")
    assert affected.select({LEAF})[0] == {ROOT, TEST}


def test_script_and_nested_fixture(tree):
    write(tree, "scripts/demo.py", "from lunarlearn.pkg import Public")
    write(tree, "tests/unit/conftest.py", "from scripts import demo")
    write(tree, TEST)
    assert affected.select({LEAF})[2] == "most test files selected"


def test_script_subprocesses_do_not_force_unrelated_tests(tree):
    benchmark = "tests/scripts/test_benchmark.py"
    tool = "tests/scripts/test_tool.py"
    script = "scripts/benchmark.py"
    write(tree, script, "import subprocess\nfrom lunarlearn.pkg import Public")
    write(tree, benchmark, "from scripts import benchmark")
    write(tree, tool, "import subprocess")
    write(tree, TEST, "import subprocess")
    assert affected.select(set()) == ({ROOT, TEST}, 13, None)
    assert affected.select({LEAF}) == ({ROOT, TEST, benchmark}, 13, None)
    assert affected.select({tool}) == ({ROOT, TEST, tool}, 13, None)
    files, total, reason = affected.select({script})
    assert len(files) == total == 13 and script in reason


def test_library_loader_called_through_test_helper(tree):
    write(tree, "lunarlearn/loader.py",
          "from importlib import import_module\ndef load_type(name): return import_module(name)")
    write(tree, "tests/unit/helper.py", "from lunarlearn.loader import load_type as load")
    write(tree, TEST, "from .helper import load")
    assert affected.select(set())[0] == {ROOT, TEST}


@pytest.mark.parametrize("source", [
    "import subprocess as sp", "from subprocess import run", "import importlib as lib",
    "from importlib import import_module as load", "__import__('something')",
])
def test_dynamic_helper_and_root_always_run_even_for_docs(tree, source):
    write(tree, TEST, "from . import helper")
    write(tree, "tests/unit/helper.py", source)
    write(tree, "docs/page.md")
    assert affected.select({"docs/page.md"}) == ({ROOT, TEST}, 11, None)


@pytest.mark.parametrize("path", [
    "lunarlearn/core/tensor.py", "lunarlearn/amp/scaler.py", "lunarlearn/train/trainer.py",
    "lunarlearn/nn/module.py", "lunarlearn/ml/base.py", "lunarlearn/nn/layers/base_layer.py",
    "tests/conftest.py", "tests/helpers/sample.py", "pyproject.toml", "tests/lunar_config.yaml",
    "scripts/check.py", "scripts/affected.py", "scripts/devtools.py", "unrecognized.bin",
])
def test_shared_or_unknown_file(tree, path):
    write(tree, path)
    files, total, reason = affected.select({path})
    assert len(files) == total == 10 and path in reason


@pytest.mark.parametrize("source", [
    "import unknown_package", "import lunarlearn.missing", "from lunarlearn.pkg import Missing",
    "from ....oops import bad", "bad syntax",
])
def test_unknown_import_or_syntax(tree, source):
    write(tree, TEST, source)
    files, total, reason = affected.select({LEAF})
    assert len(files) == total == 11 and "cannot resolve" in reason


def test_majority(tree):
    for i in range(5):
        write(tree, f"tests/unit/test_other{i}.py", "import lunarlearn.pkg")
    files, total, reason = affected.select({LEAF})
    assert len(files) == total == 10 and "most" in reason


@pytest.fixture
def repo(tree):
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True, capture_output=True)
    commit(tree)
    return tree


@pytest.mark.parametrize("move", [False, True])
def test_removed_or_moved(repo, move):
    if move:
        (repo / LEAF).rename(repo / "lunarlearn/new.py")
    else:
        (repo / LEAF).unlink()
    files, total, reason = affected.select(affected.changes("HEAD"))
    assert len(files) == total == 10 and "deleted" in reason


def test_base_includes_committed_staged_unstaged_and_new(repo, capsys):
    write(repo, LEAF, "Value = 2")
    commit(repo)
    staged = "tests/unit/test_other1.py"
    write(repo, staged, "def test_changed(): pass")
    subprocess.run(["git", "add", staged], cwd=repo, check=True, capture_output=True)
    unstaged = "tests/unit/test_other2.py"
    write(repo, unstaged, "def test_changed(): pass")
    write(repo, TEST, "def test_new(): pass")
    assert affected.changes("HEAD^") == {LEAF, TEST, staged, unstaged}
    assert check.main(["affected", "--list", "--base", "HEAD^"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "4/11" in lines[0] and set(lines[1:]) == {ROOT, TEST, staged, unstaged}
    with pytest.raises(SystemExit):
        check.main(["affected", "--list"])
    with pytest.raises(SystemExit):
        check.main(["affected", "--base", "HEAD", "--", "-k", "one"])
    assert check.main(["affected", "--base", "nonexistent", "--list"]) == check.BROKEN


def test_new_module_and_existing_importer(repo):
    write(repo, TEST, "from lunarlearn.added import value")
    commit(repo)
    write(repo, "lunarlearn/added.py", "value = 1")
    assert affected.select(affected.changes("HEAD")) == ({ROOT, TEST}, 11, None)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["empty markers", "gpu skipped", "broken collection"])
def test_affected_runs(repo, monkeypatch, capsys, case):
    monkeypatch.setattr(devtools, "find_python", lambda: sys.executable)
    monkeypatch.setattr(devtools, "output_dir", lambda tool: repo.parent / (repo.name + "-logs"))
    devtools.output_dir("check").mkdir()
    if case == "gpu skipped":
        write(repo, TEST, "import pytest\n\n\n@pytest.mark.gpu\ndef test_card():\n    pytest.skip('no card')\n")
    if case == "broken collection":
        write(repo, "tests/unit/test_other1.py", "raise RuntimeError('collection fails')")
        commit(repo)
    if case == "empty markers":
        write(repo, "docs/page.md")
    base = "HEAD^" if case == "broken collection" else "HEAD"
    result = check.main(["affected", "--base", base, "--sequential"])
    out = capsys.readouterr().out
    if case == "empty markers":
        assert result == check.OK and out.count("no tests matching") == 2
    elif case == "gpu skipped":
        assert result == check.INCOMPLETE and "GPU TESTS DID NOT RUN" in out
    else:
        assert result == check.FAILED and "collection fails" in out


@pytest.mark.parametrize("path", [
    "lunarlearn/nn/loss/loss.py", "lunarlearn/train/callbacks/callback.py", "lunarlearn/train/metrics/basemetric.py",
    "lunarlearn/data/dataloader/datasets.py", "lunarlearn/nn/layers/recurrent_base.py", "examples/demo.py",
])
def test_every_shared_name_and_example_needs_the_full_suite(tree, path):
    write(tree, path)
    files, total, reason = affected.select({path})
    assert len(files) == total == 10 and path in reason


def test_ambiguous_module_needs_the_full_suite(tree):
    write(tree, "lunarlearn/pkg/inner.py")
    files, total, reason = affected.select({LEAF})
    assert len(files) == total == 10 and "ambiguous" in reason


def test_initializer_that_exports_from_another_package(tree):
    """The definition lies outside the package, so only the export itself leads to the initializer."""
    initializer = "lunarlearn/facade/__init__.py"
    write(tree, initializer, "from lunarlearn.pkg.inner.leaf import Value")
    write(tree, TEST, "from lunarlearn.facade import Value")
    assert affected.select({initializer}) == ({ROOT, TEST}, 11, None)
    # A new export must not hide the users of the old one.
    write(tree, initializer, "from lunarlearn.pkg.inner.leaf import Value\nAdded = 1")
    assert affected.select({initializer}) == ({ROOT, TEST}, 11, None)


@pytest.mark.parametrize("source", [
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from lunarlearn.pkg import Public",
    "from examples import demo",
], ids=["type-checking", "example"])
def test_indirect_ways_to_a_module(tree, source):
    write(tree, "examples/demo.py", "from lunarlearn.pkg import Public")
    write(tree, TEST, source)
    assert affected.select({LEAF}) == ({ROOT, TEST}, 11, None)


def test_committed_move_seen_from_another_directory(repo, monkeypatch):
    """Git pairs a committed move into one rename, which would hide the old path."""
    write(repo, LEAF, "class Value:\n    pass\n" * 5)
    commit(repo)
    (repo / LEAF).rename(repo / "lunarlearn/new.py")
    commit(repo)
    monkeypatch.chdir(repo.parent)
    assert affected.changes("HEAD^") == {LEAF, "lunarlearn/new.py"}


@pytest.mark.parametrize("shared", [False, True])
def test_affected_requests_every_suite(repo, monkeypatch, shared):
    """Selected files go to all three suites. A full run uses normal discovery and accepts no empty suite."""
    suites, locks, bases = [], [], []

    def suite(self, name, marker, paths=(), workers=1, extra=(), optional=False):
        suites.append((marker, list(paths), optional))
        self.codes.append(check.OK)

    running = devtools.running

    def record(tool, conflicts):
        locks.append((tool, conflicts))
        return running(tool, ())

    monkeypatch.setattr(check.Check, "suite", suite)
    monkeypatch.setattr(check.Check, "ruff", lambda self, base: bases.append(base))
    monkeypatch.setattr(devtools, "running", record)
    monkeypatch.setattr(devtools, "run_logged", lambda *args, **kwargs: 0)
    monkeypatch.setattr(devtools, "find_python", lambda: sys.executable)
    monkeypatch.setattr(devtools, "output_dir", lambda tool: repo.parent)
    write(repo, "lunarlearn/core/new.py" if shared else TEST, "x = 1")
    assert check.main(["affected", "--base", "HEAD", "--sequential"]) == check.OK
    paths = [] if shared else [ROOT, TEST]
    assert suites == [(marker, paths, not shared) for marker in (check.FAST, check.SLOW, check.GPU)]
    assert locks == [("check full", ("compare", "mutate"))] and bases == ["HEAD"]


@pytest.mark.parametrize("extra", [[], ["--list"]])
def test_no_difference_is_an_error(repo, monkeypatch, capsys, extra):
    monkeypatch.setattr(devtools, "find_python", lambda: sys.executable)
    assert check.main(["affected", "--base", "HEAD", *extra]) == check.BROKEN
    assert "nothing changed since HEAD" in capsys.readouterr().err


@pytest.mark.parametrize("source", [
    "import lunarlearn\nx = lunarlearn.pkg.other.Other", "name = 'lunarlearn.pkg.other.Other'",
    "import pkgutil", "import os\nos.system('x')", "exec('x')", "from pathlib import Path\nPath('.').rglob('*')",
    "from lunarlearn.wrapper import restore", "from lunarlearn.replaced import Value",
], ids=["attribute", "string", "pkgutil", "system", "exec", "scan", "loader-wrapper", "replaced-export"])
def test_uses_without_a_direct_import(tree, source):
    other = "lunarlearn/pkg/other.py"
    write(tree, other, "Other = 1")
    write(tree, "lunarlearn/loader.py",
          "from importlib import import_module\ndef load_type(name): return import_module(name)")
    write(tree, "lunarlearn/wrapper.py", "from .loader import load_type\ndef restore(name): return load_type(name)")
    write(tree, "lunarlearn/replaced/__init__.py",
          "from ..pkg.inner.leaf import Value\nfrom ..pkg.other import Other\nValue = Other")
    write(tree, TEST, source)
    assert affected.select({other}) == ({ROOT, TEST}, 11, None)


@pytest.mark.parametrize("source", [
    "from .registry import TABLE\nTABLE['x'] = 1", "from .registry import register\n@register\nclass A: pass",
    "from .registry import register\nregister('x')", "def make(base): return base.__subclasses__()",
])
def test_registry_needs_the_full_suite(tree, source):
    write(tree, "lunarlearn/registry.py", "TABLE = {}\ndef register(x): return x")
    write(tree, "lunarlearn/entry.py", source)
    files, total, reason = affected.select({LEAF})
    assert len(files) == total == 10 and "regist" in reason
