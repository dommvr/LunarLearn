"""Compare the speed and the results of two versions of LunarLearn.

    python scripts/compare.py HEAD cases.py                      # HEAD against the working tree
    python scripts/compare.py 72164d4 44b22f9 cases.py --device cpu --device gpu

The file with the cases lies outside the repository and defines one function:

    import numpy as np

    def cases(xp):                       # numpy or cupy, the backend is already set
        from lunarlearn.data.augmentation.image import HistogramEqualize
        photo = xp.asarray(np.random.rand(3, 224, 224), dtype="float32")
        equalize = HistogramEqualize(p=1.0)
        return {"photo 3x224x224": lambda: equalize(photo)}

Each value takes no arguments, does the measured work and returns its result: a
Tensor, an array, a number or a list, tuple or dict of them. Include the inputs
that matter in practice: noise and photos can give opposite conclusions (K-829).

Each version is a separate copy outside the repository. The same code can run
50% slower in one process than in the next, because the memory allocator starts
in another state, and the timings inside each process look steady. Therefore
every version runs in --processes new processes, one at a time and in turns.
Each process warms up, repeats short calls in a loop of at least --min-ms,
synchronizes the GPU before reading the clock, and gives one number, its median.
The table shows the median and quartiles of these numbers. A difference counts
as clear only if the quartile ranges do not overlap and the fastest processes
differ in the same direction. One clear result can still be wrong: K-829 gave
the opposite sign in one run. Decide about code only after two runs that agree.

The whole command ends within --max-minutes. If the cases are slow, it uses
fewer processes, but at least 4, and stops early if even those do not fit.
Aim at cases of 1-50 ms: a smaller input shows the same effect. The script
refuses to start while check.py, mutate.py or another comparison runs.

Results are compared bit by bit after the same seed: values, types, shapes and
devices. Run nothing else during the measurement.

Exit codes: 0 same results, 1 different or not repeatable, 2 could not run.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pickle
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

try:
    from scripts import devtools
except ImportError:
    import devtools

SEED = 997
MIN_PROCESSES = 4  # fewer processes do not show how much the speed differs between them


# =============================================================================
# Worker: runs inside one version and answers requests, one JSON line each
# =============================================================================

def flatten(value, path="result"):
    """Yield (path, kind, NumPy array or plain value) for every leaf of a result."""
    import numpy as np

    if type(value).__module__.startswith("lunarlearn") and hasattr(value, "data"):
        for name, kind, leaf in flatten(value.data, path):
            yield name, f"{type(value).__name__} of {kind}", leaf
    elif type(value).__module__.partition(".")[0] == "cupy":
        yield path, "cupy", value.get()
    elif isinstance(value, (np.ndarray, np.generic)):
        yield path, "numpy" if isinstance(value, np.ndarray) else "numpy scalar", np.asarray(value)
    elif isinstance(value, dict):
        yield path, f"dict {list(value)}", None
        for key, item in value.items():
            yield from flatten(item, f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        yield path, f"{type(value).__name__} of {len(value)}", None
        for index, item in enumerate(value):
            yield from flatten(item, f"{path}[{index}]")
    elif value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        yield path, type(value).__name__, value
    else:
        raise TypeError(f"{path}: cannot compare {type(value).__name__}. Return arrays, Tensors or numbers.")


def worker(cases_file, device, answers):
    """Load the cases and serve requests from standard input until it closes."""
    import numpy as np

    import lunarlearn
    from lunarlearn.core.backend import backend

    if not Path(lunarlearn.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise RuntimeError(f"imported {lunarlearn.__file__} instead of the copy in {Path.cwd()}")

    def seed():
        random.seed(SEED)
        np.random.seed(SEED)
        backend.set_seed(SEED)

    def reply(content):
        answers.write(json.dumps(content) + "\n")
        answers.flush()

    if device == "gpu":
        backend.use_gpu()
    else:
        backend.use_cpu()
    seed()
    spec = importlib.util.spec_from_file_location("compare_cases", cases_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = module.cases(backend.xp)
    reply(list(cases))

    synchronize = backend.synchronize if device == "gpu" else lambda: None
    for line in sys.stdin:
        request = json.loads(line)
        case = cases[request["case"]]
        if "file" in request:
            seed()
            leaves = list(flatten(case()))
            with open(request["file"], "wb") as file:
                pickle.dump(leaves, file)
            reply(None)
            continue
        synchronize()
        start = time.perf_counter()
        for _ in range(request["loops"]):
            case()
        synchronize()
        reply((time.perf_counter() - start) / request["loops"])


class Version:
    """A copy of one version of the code with its worker process."""

    def __init__(self, revision, root):
        self.root = root
        root.mkdir()
        if revision is None:
            devtools.copy_tree(root, ("lunarlearn",))
            self.label = "working tree"
        else:
            sha = devtools.git("rev-parse", "--short", "--verify", f"{revision}^{{commit}}").decode().strip()
            with tarfile.open(fileobj=io.BytesIO(devtools.git("archive", sha, "lunarlearn"))) as tar:
                tar.extractall(root, filter="data")
            self.label = sha
        self.process = None
        self.expired = False

    def expire(self):
        """End the running worker, because the time is over."""
        self.expired = True
        if self.process and self.process.poll() is None:
            devtools.kill_tree(self.process)

    def start(self, cases_file, device):
        """Start the worker and return the names of the cases."""
        env = {**os.environ, "PYTHONPATH": str(self.root), "PYTHONIOENCODING": "utf-8"}
        self.log = self.root / f"{device}.log"
        with open(self.log, "wb") as errors:
            self.process = subprocess.Popen(
                [sys.executable, "-W", "ignore", __file__, "--worker", str(cases_file), device], cwd=self.root,
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8")
        return self.answer()

    def ask(self, **request):
        """Send one request and wait for its answer, so only one version works at a time."""
        with contextlib.suppress(OSError):  # a stopped worker is reported by answer()
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        return self.answer()

    def answer(self):
        line = self.process.stdout.readline()
        if not line:
            self.process.wait()
            if self.expired:
                raise devtools.ToolError("--max-minutes is over. Use smaller inputs or fewer cases.")
            text = self.log.read_text(encoding="utf-8", errors="replace").strip()
            raise devtools.ToolError(f"version {self.label} stopped:\n{text}")
        return json.loads(line)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                devtools.kill_tree(self.process)


# =============================================================================
# Comparison
# =============================================================================

def digest(leaf):
    """Exact identity of a leaf: -0.0 differs from 0.0, and NaN equals the same NaN."""
    if hasattr(leaf, "dtype"):
        if leaf.dtype == object:
            return repr(leaf.tolist())
        return str(leaf.dtype), leaf.shape, hashlib.sha256(leaf.tobytes()).hexdigest()
    return repr(leaf)


def difference(old, new):
    """Describe the first difference between two flattened results, or return None."""
    import numpy as np

    if [leaf[0] for leaf in old] != [leaf[0] for leaf in new]:
        return "different structure"
    for (path, old_kind, a), (_, new_kind, b) in zip(old, new, strict=True):
        if old_kind != new_kind:
            return f"{path}: {old_kind} -> {new_kind}"
        if digest(a) == digest(b):
            continue
        if not hasattr(a, "dtype"):
            return f"{path}: {a!r} -> {b!r}"
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            return f"{path}: {a.dtype} {a.shape} -> {b.dtype} {b.shape}"
        if a.dtype.kind in "fc":
            with np.errstate(all="ignore"):
                gap = np.abs(a.astype(np.result_type(a, "f8")) - b)
            finite = gap[np.isfinite(gap)]
            return f"{path}: {np.sum(~(gap == 0))} of {a.size} values, largest difference {finite.max(initial=0):.3g}"
        return f"{path}: {np.sum(a != b)} of {a.size} values"
    return None


def measure(version, case, min_ms, samples=5):
    """Return the median time of one call in the running process, in milliseconds."""
    version.ask(case=case, loops=1)  # caches, lazy layers and GPU kernels
    seconds = version.ask(case=case, loops=1)
    if 1000 * seconds < min_ms:
        seconds = version.ask(case=case, loops=3)
    loops = max(1, min(10_000, round(min_ms / 1000 / max(seconds, 1e-7))))
    return 1000 * statistics.median(version.ask(case=case, loops=loops) for _ in range(samples))


def judge_times(old, new):
    """Return the table text for the times of the old and the new processes."""
    (low, a, high), (new_low, b, new_high) = (statistics.quantiles(t, n=4, method="inclusive") for t in (old, new))
    fastest = min(new) / min(old) - 1
    clear = (low > new_high and fastest < 0) or (new_low > high and fastest > 0)
    apart = low > new_high or new_low > high
    reason = "the fastest processes disagree" if apart else "within the spread of the processes"
    return (f"{a:.4g} ms [{low:.4g}, {high:.4g}] -> {b:.4g} ms [{new_low:.4g}, {new_high:.4g}]   "
            f"{100 * (b / a - 1):+.1f}%, " + ("clear" if clear else f"NOT CLEAR, {reason}")
            + f" (fastest process {100 * fastest:+.1f}%)")


def results_twice(version, case, file):
    """Return the results of two calls after the same seed."""
    results = []
    for _ in range(2):
        version.ask(case=case, file=str(file))
        results.append(pickle.loads(file.read_bytes()))
    return results


def verdict_of(old, new):
    """Compare the results of two versions, each called twice after the same seed."""
    if difference(*old) or difference(*new):
        return "NOT REPEATABLE with the same seed"
    change = difference(old[0], new[0])
    return f"DIFFERENT, {change}" if change else "bitwise equal"


def compare(versions, cases_file, device, args, out, seconds):
    """Print the results and times of one device. Return True if all results are the same."""
    names, times, results = [], ({}, {}), ({}, {})
    start = time.perf_counter()
    print(f"\n{device}, {versions[0].label} -> {versions[1].label}", flush=True)

    def out_of_time():
        for version in versions:
            version.expire()

    # Stops a single process that takes too long. The loop below normally ends before.
    timer = threading.Timer(seconds, out_of_time)
    timer.daemon = True
    timer.start()
    try:
        for turn in range(args.processes):
            for index in (0, 1) if turn % 2 == 0 else (1, 0):
                version = versions[index]
                try:
                    names.append(version.start(cases_file, device))
                    if names[-1] != names[0] or not names[0]:
                        raise devtools.ToolError(f"the versions must have the same cases, got {names[0]} "
                                                 f"and {names[-1]}")
                    for case in names[0]:
                        if turn == 0:
                            results[index][case] = results_twice(version, case, out / "result.pickle")
                        times[index].setdefault(case, []).append(measure(version, case, args.min_ms))
                finally:
                    version.stop()
            if turn == 0:
                verdicts = {case: verdict_of(results[0][case], results[1][case]) for case in names[0]}
                for case, verdict in verdicts.items():
                    print(f"  results of {case}: {verdict}", flush=True)
            used, done = time.perf_counter() - start, turn + 1
            print(f"  process {done} of {args.processes} for each version, {used:.0f} s", flush=True)
            # The first turn also compares results, so this estimate is rather too high.
            if done < MIN_PROCESSES and used / done * MIN_PROCESSES > seconds:
                raise devtools.ToolError(
                    f"{device}: {MIN_PROCESSES} processes would take about {used / done * MIN_PROCESSES:.0f} s, more "
                    f"than the {seconds:.0f} s left. Use smaller inputs or fewer cases, or raise --max-minutes.")
            if MIN_PROCESSES <= done < args.processes and used / done * (done + 1) > seconds:
                print("  stopped here, because the next one would exceed --max-minutes")
                break
    finally:
        timer.cancel()

    print(f"  times, median [quartiles] of {done} processes")
    for case in names[0]:
        print(f"    {case}\n      {judge_times(times[0][case], times[1][case])}", flush=True)
    return set(verdicts.values()) == {"bitwise equal"}


def main(argv=None):
    devtools.use_utf8_output()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        answers = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # prints must not mix with the answers
        with contextlib.suppress(KeyboardInterrupt):
            worker(argv[1], argv[2], answers)
        return 0

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="commit before the change")
    parser.add_argument("new", nargs="?", help="commit after the change (default: the working tree)")
    parser.add_argument("cases", help="Python file with the function cases(xp)")
    parser.add_argument("--device", choices=("cpu", "gpu"), action="append", help="may be repeated (default cpu)")
    parser.add_argument("--processes", type=int, default=8, help="processes of each version (default 8)")
    parser.add_argument("--max-minutes", type=float, default=5, help="time limit of the whole command (default 5)")
    parser.add_argument("--min-ms", type=float, default=20, help="shortest measurement (default 20 ms)")
    args = parser.parse_args(argv)
    if args.processes < MIN_PROCESSES:
        parser.error(f"--processes must be at least {MIN_PROCESSES}, because the speed differs between processes")

    out, versions, start = None, [], time.perf_counter()
    try:
        python = devtools.find_python()
        if not os.path.samefile(python, sys.executable):
            # The comparison itself needs NumPy, so it runs in the test environment too.
            return subprocess.run([python, __file__, *argv]).returncode
        cases_file = Path(args.cases).resolve()
        if not cases_file.is_file():
            raise devtools.ToolError(f"no such file: {args.cases}")
        with devtools.running("compare", ("check", "mutate", "compare")):
            out = devtools.output_dir("compare")
            versions += [Version(args.old, out / "old")]
            versions += [Version(args.new, out / "new")]
            same, devices = True, list(dict.fromkeys(args.device or ["cpu"]))
            for number, device in enumerate(devices):
                left = 60 * args.max_minutes - (time.perf_counter() - start)
                same = compare(versions, cases_file, device, args, out, left / (len(devices) - number)) and same
        return 0 if same else 1
    except devtools.ToolError as exc:
        print(f"compare: {exc}", file=sys.stderr)
        return 2
    finally:
        if out:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
