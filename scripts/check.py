"""Run the tests of LunarLearn: a quick check of chosen files or the full check.

    python scripts/check.py quick tests/data/augmentation           # CPU tests of a module
    python scripts/check.py quick tests/data --gpu -n 4             # CPU and GPU tests, 4 CPU processes
    python scripts/check.py quick tests/scripts --slow              # also the slow CPU tests
    python scripts/check.py quick tests/data -- -k mixup --runxfail # the rest goes to pytest
    python scripts/check.py affected --base HEAD~2                   # include two intermediate commits
    python scripts/check.py affected --base HEAD --list              # preview working-tree changes
    python scripts/check.py full                                    # all tests
    python scripts/check.py full --sequential                       # one suite at a time, for timings

`quick` runs the given tests, the slow ones only with --slow, and ruff compared
with HEAD.
`affected` collects all tests and runs the full set of markers on selected
files. Ruff is compared with --base. No change since --base is an error. Unknown changes and shared code trigger a full run.
`full` runs the default CPU tests, then the slow CPU tests, then `gpu and not
slow`, and the same ruff check. It does not start next to mutate.py. The GPU
tests always use one process. By
default they run next to the CPU tests, which gives the same results in less
time. The times of such a run say nothing about the 2-minute limit of the CPU
tests: measure that with --sequential.

The output is short, but every failure is printed in full. The first lines name
the Python that runs the tests and the directory of the complete logs. Exit codes:
    0  every requested test ran and passed
    1  a test failed, new ruff problems, or files changed during the run
    2  the script could not run the tests
    3  nothing failed, but GPU tests were skipped or missing: this is not a pass
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter

try:
    from scripts import affected, devtools
except ImportError:
    import affected
    import devtools

FAST = "not slow and not gpu and not network"
SLOW = "slow and not gpu and not network"
GPU = "gpu and not slow"
LINTED = ("lunarlearn", "tests", "scripts")

OK, FAILED, BROKEN, INCOMPLETE = 0, 1, 2, 3


class Check:
    """Run pytest suites, print one line for each and collect the worst outcome."""

    def __init__(self, python, out):
        self.python, self.out = python, out
        self.codes, self.reports = [], []
        self.lock = threading.Lock()

    def say(self, text):
        with self.lock:
            print(text, flush=True)

    def suite(self, name, marker, paths=(), workers=1, extra=(), optional=False):
        """Run one pytest process (or `workers` CPU processes) and judge its results."""
        slug = name.replace(" ", "-").lower()
        log, junit = self.out / f"{slug}.log", self.out / f"{slug}.xml"
        parallel = ["-n", str(workers), "--dist", "loadfile"] if workers > 1 else []
        command = [self.python, "-m", "pytest", "-q", "-m", marker, *parallel, *extra, *paths,
                   f"--junitxml={junit}", f"--basetemp={self.out / slug}",
                   "-o", f"cache_dir={self.out / 'cache'}"]
        start = time.perf_counter()
        try:
            code = devtools.run_logged(command, log, env=devtools.with_kernel_cache())
            if optional and code == 5:
                verdict, text = OK, f"no tests matching {marker!r} in selected files"
            else:
                verdict, text = self.judge(code, junit, log, marker)
        except Exception as exc:  # a crash in a thread must not look like a pass
            verdict, text = BROKEN, f"{type(exc).__name__}: {exc}\n{last_lines(log)}"
        seconds = time.perf_counter() - start
        # A failed test can point to nested process logs under its tmp_path.
        if verdict == OK:
            shutil.rmtree(self.out / slug, ignore_errors=True)
        self.codes.append(verdict)
        head, _, details = text.partition("\n")
        self.say(f"{name:9} {'ok' if verdict == OK else 'NOT OK':6} {head}  [{seconds:.0f} s]")
        if details:
            self.reports.append(f"===== {name} =====\n{details}")

    @staticmethod
    def judge(code, junit, log, marker):
        """Return the verdict and a text: one summary line, then the details."""
        gpu = marker == GPU
        if code == 5:  # pytest: no tests collected
            return (INCOMPLETE if gpu else FAILED), "no tests selected"
        try:
            results = devtools.read_junit(junit)
        except devtools.ToolError as exc:
            return FAILED, f"pytest exit code {code}, {exc}\n{last_lines(log)}"
        skipped = "\n".join(f"skipped: {test}: {reason}" for test, reason in results.skipped[:20])
        if code != 0 or results.failed or results.errors:
            return FAILED, f"{results}, pytest exit code {code}\n{failures(log)}"
        if gpu and results.skipped:
            return INCOMPLETE, f"{results}. GPU TESTS DID NOT RUN\n{skipped}"
        if results.ran == 0:
            return FAILED, f"{results}. No test ran\n{skipped}"
        return OK, f"{results}\n{skipped}" if skipped else str(results)

    def ruff(self, base="HEAD"):
        """Compare the ruff problems of the working tree with a commit."""
        try:
            now = lint(self.python, devtools.REPO)
            head = self.out / "head"
            with tarfile.open(fileobj=io.BytesIO(devtools.git("archive", base))) as tar:
                tar.extractall(head, filter="data")
            before = lint(self.python, head)
            shutil.rmtree(head, ignore_errors=True)
        except (devtools.ToolError, OSError, ValueError) as exc:
            self.codes.append(BROKEN)
            self.say(f"ruff      NOT OK {exc}")
            return
        # Counted per file and rule, because line numbers move with every edit.
        new = Counter((f, rule) for f, rule, _ in now) - Counter((f, rule) for f, rule, _ in before)
        library = sum(not f.startswith("scripts/") for f, _, _ in now)
        self.codes.append(FAILED if new else OK)
        self.say(f"ruff      {'NOT OK' if new else 'ok':6} {library} problems in lunarlearn tests, "
                 f"{len(now) - library} in scripts, {sum(new.values())} more than {base}")
        if new:
            lines = [f"{f}:{line} {rule}" for f, rule, line in now if (f, rule) in new]
            self.reports.append("===== ruff, files and rules with new problems =====\n" + "\n".join(lines))


def lint(python, root):
    """Return (file, rule, line) of every ruff problem below root."""
    paths = [name for name in LINTED if (root / name).is_dir()]
    out = subprocess.run([python, "-m", "ruff", "check", "--no-cache", "--output-format=json", *paths],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    if out.returncode not in (0, 1):
        raise devtools.ToolError(f"ruff failed: {out.stderr.strip()}")
    base = os.path.realpath(root)
    return [(os.path.relpath(os.path.realpath(p["filename"]), base).replace(os.sep, "/"),
             p["code"], p["location"]["row"]) for p in json.loads(out.stdout)]


def last_lines(log, count=60):
    """Return the end of a log, for runs without a usable report."""
    if not log.is_file():
        return ""
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])


def failures(log):
    """Return every error and failure of a pytest log in full, with the closing summary."""
    text = log.read_text(encoding="utf-8", errors="replace")
    section = re.search(r"^=+ (ERRORS|FAILURES) =+$", text, re.M)
    return text[section.start():].rstrip() if section else last_lines(log)


def main(argv=None):
    devtools.use_utf8_output()
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    quick = commands.add_parser("quick", help="CPU tests of the given files or directories, and ruff")
    quick.add_argument("paths", nargs="+")
    quick.add_argument("--gpu", action="store_true", help="also run the GPU tests of these paths")
    quick.add_argument("--slow", action="store_true", help="also run the slow CPU tests of these paths")
    quick.add_argument("-n", type=int, default=1, help="CPU test processes (default 1)")
    full = commands.add_parser("full", help="all CPU tests, slow CPU tests, GPU tests and ruff")
    changed = commands.add_parser("affected", help="tests affected by changes since a commit")
    changed.add_argument("--base", required=True, help="last commit before the task")
    changed.add_argument("--list", action="store_true", help="only print selected files")
    for mode in (full, changed):
        mode.add_argument("--sequential", action="store_true", help="CPU first, then GPU, nothing in parallel")
    args = parser.parse_args(argv)
    if args.command != "quick" and extra:
        parser.error(f"{args.command} takes no pytest arguments, because they could leave tests out")

    try:
        if args.command == "affected" and args.list:
            selection(args.base, listing=True)
            return OK
        python, version = devtools.find_python(), devtools.code_version()
        for path in getattr(args, "paths", []):
            if not (devtools.REPO / path.split("::")[0]).exists():
                raise devtools.ToolError(f"no such test path: {path}")
    except devtools.ToolError as exc:
        print(f"check: {exc}", file=sys.stderr)
        return BROKEN

    try:
        full = args.command != "quick"
        with devtools.running("check full" if full else "check quick", ("compare", "mutate") if full else ("compare",)):
            # Created after the lock, so a refused run leaves no empty directory of logs.
            return run(args, extra, python, version, devtools.output_dir("check"))
    except devtools.ToolError as exc:
        print(f"check: {exc}", file=sys.stderr)
        return BROKEN


def selection(base, listing=False):
    """Print the decision. None means pytest should use normal full discovery."""
    changed = affected.changes(base)
    if not changed:
        raise devtools.ToolError(f"nothing changed since {base}, so there is nothing to check. "
                                 "Give the last commit before the task as --base.")
    files, total, reason = affected.select(changed)
    print(f"Selected {len(files)}/{total} test files" + (f" (full: {reason})" if reason else ""), flush=True)
    if listing:
        for path in sorted(files):
            print(path)
    return None if reason else sorted(files)


def run(args, extra, python, version, out):
    """Run the chosen suites and print the result. Return the exit code."""
    check, before, start = Check(python, out), devtools.code_state(), time.perf_counter()
    print(f"check {args.command}, code {version}\npython {python}\nlogs {out}", flush=True)
    paths = selection(args.base) if args.command == "affected" else None
    check.ruff(args.base if args.command == "affected" else "HEAD")
    if args.command == "quick":
        cpu = [lambda: check.suite("CPU", FAST, args.paths, args.n, extra)]
        if args.slow:
            cpu.append(lambda: check.suite("CPU slow", SLOW, args.paths, args.n, extra))
        gpu = [lambda: check.suite("GPU", GPU, args.paths, 1, extra)] if args.gpu else []
        sequential = False
    else:
        sequential = args.sequential
        # Next to the GPU tests one core stays free for their process.
        workers = max(1, min(4, os.cpu_count() or 1) - (not sequential))
        if paths is not None:
            # Explicit paths alone hide duplicate filenames and broken imports elsewhere.
            log = out / "collection.log"
            command = [python, "-m", "pytest", "--collect-only", "-q", "-m", "",
                       "-o", f"cache_dir={out / 'cache'}", f"--basetemp={out / 'collect'}"]
            if devtools.run_logged(command, log, env=devtools.with_kernel_cache()):
                check.codes.append(FAILED)
                check.reports.append(failures(log))
                paths = []
            else:
                check.say("Collected all tests")
        subset = paths is not None
        cpu = [lambda: check.suite("CPU", FAST, paths or (), workers, optional=subset),
               lambda: check.suite("CPU slow", SLOW, paths or (), workers, optional=subset)]
        gpu = [lambda: check.suite("GPU", GPU, paths or (), optional=subset)]
        if paths == []:
            check.say("No test files to run")
            cpu, gpu = [], []
    lanes = [cpu + gpu] if sequential else [cpu, gpu]
    threads = [threading.Thread(target=lambda lane=lane: [job() for job in lane]) for lane in lanes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for report in check.reports:
        print(f"\n{report}")
    if devtools.code_state() != before:
        check.codes.append(FAILED)
        print("\nPython files changed during the run, so the results mix two versions. Run it again.")
    worst = next(code for code in (FAILED, BROKEN, INCOMPLETE, OK) if code in check.codes)
    verdict = {OK: "PASSED", FAILED: "FAILED", BROKEN: "ERROR: the check could not run",
               INCOMPLETE: "INCOMPLETE: GPU tests did not run"}[worst]
    if args.command == "quick" and not args.gpu:
        verdict += " (CPU only, GPU tests not requested)"
    print(f"\n{verdict}  [{time.perf_counter() - start:.0f} s]  logs: {out}", flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
