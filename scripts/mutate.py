"""Check that the tests notice deliberate faults (sensitivity check, AGENTS.md section 5).

    python scripts/mutate.py faults.toml
    python scripts/mutate.py faults.toml --only "scale" --only "padding"
    python scripts/mutate.py faults.toml --gpu
    python scripts/mutate.py faults.toml --patch fixes.diff    # type T, bugs still marked xfail

The list of faults is a TOML file outside the repository:

    tests = ["tests/data/augmentation"]   # default tests of every fault

    [[fault]]
    name = "scale multiplied instead of divided"
    file = "lunarlearn/data/augmentation/image.py"
    old = "x / scale"
    new = "x * scale"
    tests = ["tests/data/augmentation/test_image.py"]   # optional: tried before the default tests
    count = 1                                           # optional: how often `old` occurs

Use '''...''' for code with quotes or several lines. `old` must occur exactly
`count` times (default 1), so a fault that would change nothing is an error.

With a long list, give each fault the test file that should notice it. The
default tests, for example the whole directory, then run only for the faults
that this file misses, so the check is as strict as with the default tests alone.

Every fault gets its own copy of the working tree outside the repository, and
several copies run at the same time. Before any fault the tests must pass on
an unchanged copy, and lunarlearn must be imported from that copy. --patch
applies temporary fixes to every copy and adds --runxfail; `old` is then
matched against the fixed code. --gpu runs the GPU tests, one process at a
time, for the faults that the CPU tests do not detect.

Results, of which only the first counts as detection:
    detected         the body of a test failed
    NOT DETECTED     all tests passed: a test is missing
    NOT IMPORTABLE   a syntax or import error, no test looked at the fault
    TEST ERROR       only a fixture or the collection failed, or pytest crashed
    TIMEOUT          the tests did not finish

Exit codes: 0 all faults detected, 1 some were not, 2 the check could not run.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts import devtools
except ImportError:
    import devtools

FAST = "not slow and not gpu and not network"
GPU = "gpu and not slow"
DETECTED, MISSED = "detected", "NOT DETECTED"
IMPORT, ERROR, TIMEOUT = "NOT IMPORTABLE", "TEST ERROR", "TIMEOUT"

# pytest plugin placed in every copy: writes down which lunarlearn the tests used.
GUARD = '''\
import os
import sys


def pytest_unconfigure():
    module = sys.modules.get("lunarlearn")
    with open(os.environ["MUTATE_ORIGIN"], "w", encoding="utf-8") as file:
        file.write(getattr(module, "__file__", None) or "")
'''


@dataclass
class Fault:
    """One deliberate change of library or developer script code."""

    name: str
    file: str
    old: str
    new: str
    tests: tuple          # test paths of the first run
    count: int = 1
    default: tuple = ()   # test paths of the second run, for a fault that the first one missed

    @property
    def runs(self):
        """Test paths of the possible runs, in order."""
        return [tests for tests in (self.tests, self.default) if tests]

    @property
    def module(self):
        """Dotted name of the changed module."""
        parts = Path(self.file).with_suffix("").parts
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)

    def change(self, text):
        """Return the changed source. Text that does not fit is an error, not a result."""
        found = text.count(self.old)
        if found != self.count:
            raise devtools.ToolError(f"fault '{self.name}': `old` occurs {found} times in {self.file}, "
                                     f"expected {self.count}")
        return text.replace(self.old, self.new)


def read_faults(path, only=()):
    """Read and validate the TOML list of faults."""
    try:
        document = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise devtools.ToolError(f"{path}: {exc}") from exc
    unknown = set(document) - {"tests", "fault"}
    if unknown or not document.get("fault"):
        raise devtools.ToolError(f"{path}: expected `tests` and [[fault]] tables, "
                                 f"unknown keys: {sorted(unknown) or 'none'}")
    faults, default = [], document.get("tests", [])
    for number, table in enumerate(document["fault"], 1):
        entry = {"tests": default, **table}
        label = entry.get("name", f"number {number}")
        if set(entry) - {"name", "file", "old", "new", "tests", "count"} or \
                not {"name", "file", "old", "new"} <= set(entry):
            raise devtools.ToolError(f"fault '{label}': needs name, file, old and new; "
                                     "tests and count are optional")
        entry["file"] = Path(entry["file"]).as_posix()
        if not entry["file"].startswith(("lunarlearn/", "scripts/")) or ".." in entry["file"] \
                or not entry["file"].endswith(".py") \
                or not (devtools.REPO / entry["file"]).is_file():
            raise devtools.ToolError(f"fault '{label}': no such library or script file: {entry['file']}")
        if not entry["old"] or entry["old"] == entry["new"]:
            raise devtools.ToolError(f"fault '{label}': `old` is empty or equal to `new`")
        if isinstance(default, str) or isinstance(entry["tests"], str) or not entry["tests"]:
            raise devtools.ToolError(f"fault '{label}': `tests` must be a list of test paths")
        for test in [*entry["tests"], *default]:
            if not (devtools.REPO / test.split("::")[0]).exists():
                raise devtools.ToolError(f"fault '{label}': no such test path: {test}")
        entry["default"] = tuple(default) if default != entry["tests"] else ()
        faults.append(Fault(**{**entry, "tests": tuple(entry["tests"])}))
    names = [fault.name for fault in faults]
    if len(set(names)) != len(names):
        raise devtools.ToolError("two faults have the same name")
    if only:
        faults = [f for f in faults if any(text.lower() in f.name.lower() for text in only)]
        if not faults:
            raise devtools.ToolError(f"no fault name contains {' or '.join(only)}")
    return faults


class Runner:
    """Run pytest on copies of one prepared tree."""

    def __init__(self, python, out, extra):
        self.python, self.out, self.extra = python, out, list(extra)
        self.template = out / "template"
        self.timeout = {}                  # (marker, tests) -> seconds
        self.gpu_lock = threading.Lock()   # the GPU tests always use one process

    def prepare(self, patch=None, *, scripts=False):
        """Copy the working tree once, with LF line ends, and apply the patch."""
        self.template.mkdir()
        devtools.copy_tree(self.template)
        for path in self.template.rglob("*.py"):
            data = path.read_bytes()
            if b"\r\n" in data:
                path.write_bytes(data.replace(b"\r\n", b"\n"))
        if patch:
            self.apply_patch(patch)
        if scripts:
            # The benchmark and check tests query HEAD. Keep the fixture local
            # to the copies, without linking them to the developer's repository.
            for args in (["init", "-q", "-b", "mutation"], ["add", "."],
                         ["-c", "user.name=test", "-c", "user.email=test@example.com",
                          "commit", "-qm", "Unmodified test copy"]):
                result = subprocess.run(["git", *args], cwd=self.template, capture_output=True)
                if result.returncode:
                    raise devtools.ToolError(result.stderr.decode("utf-8", "replace"))
        (self.template / "mutate_guard.py").write_text(GUARD, encoding="utf-8")
        # Bytecode is normally matched by time and size, so "+" changed to "-" within one
        # second would run the old code. These files are matched by a hash of the source.
        subprocess.run([self.python, "-m", "compileall", "-q", "--invalidation-mode", "checked-hash", "lunarlearn"],
                       cwd=self.template, capture_output=True)

    def apply_patch(self, patch):
        """Apply a git diff to the template and make sure that it changed something."""
        try:
            data = Path(patch).read_bytes()
        except OSError as exc:
            raise devtools.ToolError(f"--patch: {exc}") from exc
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):  # `>` in Windows PowerShell
            data = data.decode("utf-16").encode("utf-8")
        before = {p: p.read_bytes() for p in self.template.rglob("*.py")}
        # Outside a repository git apply patches plain files below the current directory.
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(self.out)}
        result = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=self.template, env=env,
                                input=data.replace(b"\r\n", b"\n"), capture_output=True)
        if result.returncode != 0:
            raise devtools.ToolError("--patch: " + result.stderr.decode("utf-8", "replace").strip())
        if before == {p: p.read_bytes() for p in self.template.rglob("*.py")}:
            raise devtools.ToolError("--patch changed no Python file")

    def environment(self, root):
        """Environment of a test process: the copy comes first on the import path."""
        env = {**devtools.with_kernel_cache(), "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1",
               "MUTATE_ORIGIN": str(root / "origin.txt")}
        return devtools.one_blas_thread(env)

    def import_error(self, root, modules):
        """Import the modules from the copy. Return an error text or None."""
        code = ("import importlib, sys; import lunarlearn; print(lunarlearn.__file__); "
                "[importlib.import_module(name) for name in sys.argv[1:]]")
        out = subprocess.run([self.python, "-W", "ignore", "-c", code, *modules], cwd=root, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", env=self.environment(root))
        if out.stdout.strip():
            self.check_origin(root, out.stdout.splitlines()[0])
        return out.stderr.strip() or "import failed" if out.returncode != 0 else None

    @staticmethod
    def check_origin(root, origin):
        """Stop if the tests imported another lunarlearn than the one in the copy."""
        if not Path(origin).resolve().is_relative_to(root.resolve()):
            raise devtools.ToolError(f"the tests imported {origin} instead of the copy in {root}")

    def pytest(self, root, tests, marker, stop=True):
        """Run the tests on a copy. Return (exit code, results or None, log)."""
        name = "gpu" if marker == GPU else "cpu"
        log, junit, origin = root / f"{name}.log", root / f"{name}.xml", root / "origin.txt"
        origin.unlink(missing_ok=True)
        command = [self.python, "-m", "pytest", "-q", "-p", "mutate_guard", "-p", "no:cacheprovider", "-m", marker,
                   *(["-x"] if stop else []), *self.extra, *tests, f"--junitxml={junit}",
                   f"--basetemp={root / 'tmp'}"]
        code = devtools.run_logged(command, log, cwd=root, env=self.environment(root),
                                   timeout=self.timeout.get((marker, tests), 1200))
        if code is not None and origin.is_file() and origin.read_text(encoding="utf-8"):
            self.check_origin(root, origin.read_text(encoding="utf-8"))
        try:
            return code, devtools.read_junit(junit), log
        except devtools.ToolError:
            return code, None, log

    def baseline(self, tests, modules, marker, optional, slack):
        """The tests must pass on an unchanged copy. Return False if none are selected."""
        root = self.copy()
        problem = self.import_error(root, modules)
        if problem:
            raise devtools.ToolError(f"the unchanged copy cannot import {', '.join(modules)}:\n{problem}")
        start = time.perf_counter()
        code, results, log = self.pytest(root, tests, marker, stop=False)
        if code == 5 and optional:
            return False
        if code != 0 or results is None or not results.passed or (marker == GPU and results.skipped):
            raise devtools.ToolError(f"the tests do not pass before any fault ({' '.join(tests)}, {marker}): "
                                     f"{results or 'no results'}, exit code {code}. Log: {log}\n{tail(log, 25)}")
        seconds = time.perf_counter() - start
        self.timeout[marker, tests] = max(60, slack * seconds)
        print(f"unchanged copy: {results}  [{seconds:.0f} s, {marker}] {' '.join(tests)}", flush=True)
        shutil.rmtree(root, ignore_errors=True)
        return True

    def copy(self):
        """Create a separate copy of the prepared tree."""
        root = Path(tempfile.mkdtemp(prefix="copy-", dir=self.out))
        shutil.copytree(self.template, root, dirs_exist_ok=True)
        return root

    def judge(self, fault, markers):
        """Run one fault until some tests notice it. Return (status, detail).

        `markers` maps test paths to the markers that select any of their tests.
        """
        root = self.copy()
        path = root / fault.file
        source = fault.change(path.read_text(encoding="utf-8"))
        path.write_text(source, encoding="utf-8", newline="\n")
        try:
            compile(source, fault.file, "exec")
        except SyntaxError as exc:
            return IMPORT, f"{type(exc).__name__}: {exc}"
        problem = self.import_error(root, [fault.module])
        if problem:
            return IMPORT, problem.splitlines()[-1]
        status, detail = MISSED, "no tests selected"
        # The GPU tests come last, because only one process at a time may run them.
        for marker, tests in [(m, t) for m in (FAST, GPU) for t in fault.runs if m in markers[t]]:
            if marker == GPU:
                with self.gpu_lock:
                    status, detail = self.outcome(*self.pytest(root, tests, marker))
            else:
                status, detail = self.outcome(*self.pytest(root, tests, marker))
            if status != MISSED:
                break
        if status in (DETECTED, MISSED):
            shutil.rmtree(root, ignore_errors=True)
        return status, detail

    @staticmethod
    def outcome(code, results, log):
        """Translate one pytest run into a status."""
        if code is None:
            return TIMEOUT, f"log: {log}"
        if results is None:
            return ERROR, f"pytest exit code {code}, log: {log}"
        # A strict xfail that starts to pass is reported as a failure, but no assertion failed.
        real = [(test, text) for test, text in results.failed if "[XPASS(strict)]" not in text]
        if code == 1 and real:
            test, text = real[0]
            return DETECTED, f"{test}: {' '.join(text.split())[:110]}"
        if code == 0 and results.passed:
            return MISSED, str(results)
        kind = "only XPASS(strict)" if results.failed else str(results)
        return ERROR, f"{kind}, exit code {code}, log: {log}"


def tail(log, count):
    """Return the last lines of a log."""
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])


def main(argv=None):
    devtools.use_utf8_output()
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("faults", help="TOML file with the list of faults")
    parser.add_argument("--only", action="append", default=[], metavar="TEXT", help="faults whose name contains TEXT")
    parser.add_argument("--gpu", action="store_true", help="GPU tests for faults that the CPU tests miss")
    parser.add_argument("--patch", help="git diff with temporary fixes, adds --runxfail")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="copies tested at the same time")
    parser.add_argument("--slack", type=float, default=6, help="timeout as a multiple of the unchanged run (min. 60 s)")
    args = parser.parse_args(argv)
    try:
        with devtools.running("mutate", ("compare", "check full")):
            return run(args, extra)
    except devtools.ToolError as exc:
        print(f"mutate: {exc}", file=sys.stderr)
        return 2


def run(args, extra):
    """Test all faults and print the results. Return the exit code."""
    start, out = time.perf_counter(), None
    try:
        faults = read_faults(args.faults, args.only)
        out = devtools.output_dir("mutate")
        runner = Runner(devtools.find_python(), out, [*(["--runxfail"] if args.patch else []), *extra])
        runner.prepare(args.patch, scripts=any(f.file.startswith("scripts/") for f in faults))
        # Every fault must fit before the first test starts.
        for fault in faults:
            fault.change((runner.template / fault.file).read_text(encoding="utf-8"))
        print(f"{len(faults)} faults, code {devtools.code_version()}", flush=True)

        with ThreadPoolExecutor(max(1, args.jobs)) as pool:
            groups = {}
            for fault in faults:
                for tests in fault.runs:
                    groups.setdefault(tests, set()).add(fault.module)
            markers = {tests: [] for tests in groups}
            for marker in [FAST, GPU] if args.gpu else [FAST]:
                # Several GPU baselines would share the card, so they run one by one.
                run = map if marker == GPU else pool.map
                found = run(lambda item, m=marker: runner.baseline(item[0], sorted(item[1]), m, args.gpu, args.slack),
                            groups.items())
                for tests, selected in zip(groups, list(found), strict=True):
                    markers[tests] += [marker] if selected else []
            empty = [" ".join(tests) for tests in groups if not markers[tests]]
            if empty:
                raise devtools.ToolError(f"no tests selected in {'; '.join(empty)}")
            jobs = {pool.submit(runner.judge, fault, markers): fault for fault in faults}
            outcomes = {}
            for job in as_completed(jobs):
                name, (status, detail) = jobs[job].name, job.result()
                outcomes[name] = status
                print(f"{status:15} {name}\n{'':15}   {detail}", flush=True)
    finally:
        if out:
            shutil.rmtree(out / "template", ignore_errors=True)

    print()
    for status in (DETECTED, MISSED, IMPORT, ERROR, TIMEOUT):
        names = [fault.name for fault in faults if outcomes[fault.name] == status]
        if names:
            print(f"{status}: {len(names)}" + ("" if status == DETECTED else " (" + "; ".join(names) + ")"))
    print(f"[{time.perf_counter() - start:.0f} s]  copies with errors: {out}")
    return 0 if set(outcomes.values()) == {DETECTED} else 1


if __name__ == "__main__":
    sys.exit(main())
