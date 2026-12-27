"""Shared helpers of check.py, mutate.py and compare.py: environment, processes, results.

Only the Python standard library is used, so any Python 3.11+ can start the
scripts. The tests themselves run in the conda environment `lunarlearn`.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = ("lunarlearn", "tests", "scripts", "examples")
SKIPPED_NAMES = {"__pycache__", ".DS_Store", "tekst.txt"}


class ToolError(Exception):
    """The script cannot give a result: a wrong argument or a broken environment."""


def use_utf8_output():
    """Print Polish text and test output on Windows consoles and pipes."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# =============================================================================
# Environment
# =============================================================================

def find_python():
    """Return the interpreter that runs the tests.

    LUNAR_PYTHON comes first, then the active environment if it can run the
    tests, then the conda environment `lunarlearn`.
    """
    chosen = os.environ.get("LUNAR_PYTHON")
    if chosen:
        if not Path(chosen).is_file():
            raise ToolError(f"LUNAR_PYTHON points to a missing file: {chosen}")
        return chosen
    site = Path(sys.prefix) / ("Lib" if os.name == "nt" else f"lib/python3.{sys.version_info[1]}") / "site-packages"
    if all((site / name).is_dir() for name in ("pytest", "torch", "numpy")):
        return sys.executable
    listing = Path.home() / ".conda" / "environments.txt"
    if listing.is_file():
        for line in listing.read_text(encoding="utf-8").splitlines():
            env = Path(line.strip())
            python = env / ("python.exe" if os.name == "nt" else "bin/python")
            if env.name == "lunarlearn" and python.is_file():
                return str(python)
    raise ToolError("No Python with pytest and torch found. Activate the conda environment "
                    "`lunarlearn` or set LUNAR_PYTHON to its python executable.")


def output_dir(tool):
    """Create a new directory outside the repository for logs and temporary files."""
    root = Path(tempfile.gettempdir()) / "lunarlearn-tools"
    root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{tool}-", dir=root))


def lock_dir():
    """Directory of the lock files, shared by all copies of the repository."""
    return Path(tempfile.gettempdir()) / "lunarlearn-tools" / "running"


def _try_lock(file):
    """Lock an open file. Return False if another process holds the lock."""
    try:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextmanager
def running(tool, conflicts):
    """Register a running script. ToolError if a script from `conflicts` runs now.

    A name may contain a mode: "check" in `conflicts` means every run of
    check.py, "check full" only the full check. Timings are wrong when tests or
    another measurement use the machine, and two long checks at the same time
    slow each other down. The operating system releases a lock when its process
    ends, also after a kill.
    """
    folder = lock_dir()
    folder.mkdir(parents=True, exist_ok=True)
    # Registered first and checked second: of two scripts started together at least one stops.
    own = folder / f"{tool}-{os.getpid()}-{time.time_ns()}.lock"
    with open(own, "a+b") as file:
        _try_lock(file)
        try:
            for other in folder.glob("*.lock"):
                name = other.name.partition("-")[0]
                script, _, mode = name.partition(" ")
                if other == own or not {name, script} & set(conflicts):
                    continue
                try:
                    with open(other, "a+b") as handle:
                        free = _try_lock(handle)
                except OSError:
                    continue
                if not free:
                    raise ToolError(f"{script}.py {mode}".rstrip() + " is running now. Wait for it to end: at the "
                                    "same time both would be slower and timings would be wrong.")
                other.unlink(missing_ok=True)
            yield
        finally:
            file.close()
            own.unlink(missing_ok=True)


def with_kernel_cache(env=None):
    """Return an environment in which CuPy can save its compiled kernels.

    The Codex sandbox may read ~/.cupy but not write to it. On Windows Python's
    tempfile answers a refused write with another file name, practically forever,
    so a GPU test would hang at its first new kernel. The directory next to the
    logs is writable for everyone and stays between runs, so kernels are compiled
    once. A CUPY_CACHE_DIR that is already set wins.
    """
    env = dict(os.environ if env is None else env)
    if not env.get("CUPY_CACHE_DIR"):
        cache = Path(tempfile.gettempdir()) / "lunarlearn-tools" / "cupy_cache"
        cache.mkdir(parents=True, exist_ok=True)
        env["CUPY_CACHE_DIR"] = str(cache)
    return env


def one_blas_thread(env=None):
    """Return an environment with one BLAS thread, for processes that share the CPU."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    return {**(os.environ if env is None else env), **dict.fromkeys(names, "1")}


# =============================================================================
# Code versions
# =============================================================================

def git(*args):
    """Run a read-only git command in the repository and return its output."""
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, stdin=subprocess.DEVNULL)
    if out.returncode != 0:
        raise ToolError(f"git {' '.join(args)}: {out.stderr.decode('utf-8', 'replace').strip()}")
    return out.stdout


def code_version():
    """Describe the tested code as `<sha> (clean)` or `<sha> + uncommitted changes`."""
    head = git("rev-parse", "--short", "HEAD").decode().strip()
    return f"{head} + uncommitted changes" if git("status", "--porcelain").strip() else f"{head} (clean)"


def code_state():
    """Map every Python file to its size and time, to notice edits during a run."""
    files = [REPO / "pyproject.toml"]
    for name in CODE:
        files += (REPO / name).rglob("*.py")
    return {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.is_file()}


def copy_tree(target, names=CODE):
    """Copy the working tree, with uncommitted changes and without bytecode."""
    def ignored(_, entries):
        return [name for name in entries if name in SKIPPED_NAMES]
    for name in names:
        if (REPO / name).is_dir():
            shutil.copytree(REPO / name, target / name, ignore=ignored)
    shutil.copy2(REPO / "pyproject.toml", target)


# =============================================================================
# Processes and pytest results
# =============================================================================

def run_logged(command, log, cwd=None, env=None, timeout=None):
    """Run a command with its output in a file. Return the exit code, or None on timeout."""
    with open(log, "wb") as stream:
        process = subprocess.Popen(command, cwd=cwd or REPO, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            return process.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            # Clean up on Ctrl+C as well as on timeout.
            if process.poll() is None:
                kill_tree(process)


def kill_tree(process):
    """Stop a process tree. Warn on stderr if Windows cannot confirm cleanup."""
    if os.name != "nt":
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return

    timeout = 5
    stage = "taskkill"
    try:
        result = subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)
        if result.returncode == 0:
            stage = "waiting for child after taskkill"
            process.wait(timeout=timeout)
            return
        reason = f"taskkill exited with code {result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        reason = f"{stage} failed: {exc}"

    # The Popen handle still identifies our child even if taskkill was denied.
    # It cannot tell us whether any grandchildren survived.
    if process.poll() is None:
        try:
            process.kill()
            process.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            if process.poll() is None:  # The child may have exited during kill().
                reason += f", child termination failed: {exc}"
    print(f"Warning: cannot confirm termination of process tree for PID {process.pid}: {reason}",
          file=sys.stderr)


@dataclass
class Results:
    """Outcomes of one pytest run, read from its JUnit file."""

    passed: int = 0
    xfailed: int = 0
    skipped: list = field(default_factory=list)   # (test, reason)
    failed: list = field(default_factory=list)    # (test, message), the test body failed
    errors: list = field(default_factory=list)    # (test, message), setup, teardown or collection

    @property
    def ran(self):
        """Number of tests that were executed."""
        return self.passed + self.xfailed + len(self.failed) + len(self.errors)

    def __str__(self):
        parts = [f"{self.passed} passed", f"{len(self.failed)} failed"]
        parts += [f"{len(self.errors)} errors"] if self.errors else []
        return ", ".join([*parts, f"{len(self.skipped)} skipped", f"{self.xfailed} xfailed"])


def read_junit(path):
    """Read a JUnit file written by pytest. A missing or cut file raises ToolError."""
    try:
        cases = ET.parse(path).getroot().iter("testcase")
    except (OSError, ET.ParseError) as exc:
        raise ToolError(f"pytest wrote no results: {exc}") from exc
    results = Results()
    for case in cases:
        name = "::".join(filter(None, (case.get("classname"), case.get("name"))))
        outcome = {child.tag: child for child in case}
        # A test can fail and also have an error in its teardown.
        for tag, found in (("failure", results.failed), ("error", results.errors)):
            if tag in outcome:
                found.append((name, outcome[tag].get("message") or ""))
        if "skipped" in outcome and outcome["skipped"].get("type") == "pytest.xfail":
            results.xfailed += 1
        elif "skipped" in outcome:
            results.skipped.append((name, outcome["skipped"].get("message") or ""))
        elif "failure" not in outcome and "error" not in outcome:
            results.passed += 1
    return results
