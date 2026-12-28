"""Check the developer scripts, mostly on cases where they must not report success.

check.py, mutate.py and compare.py run on a tiny repository with a fake
`lunarlearn` package, so no test imports the real library in a new process.
"""

import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Timer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check, compare, context, devtools, mutate

FAKE_PACKAGE = {
    "pyproject.toml": """
        [tool.pytest.ini_options]
        addopts = '-m "not slow and not gpu and not network"'
        markers = ["slow: s", "gpu: g", "network: n"]
        """,
    "lunarlearn/__init__.py": "",
    "lunarlearn/half.py": "def half(x):\n    return x / 2\n\n\ndef label():\n    return 'half of x'\n",
    "tests/test_half.py": """
        import pytest

        from lunarlearn.half import half


        @pytest.fixture
        def four():
            return half(8)


        def test_half():
            assert half(3) == 1.5


        def test_fixture(four):
            assert four
        """,
}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with the fake package, used by the scripts instead of LunarLearn."""
    root = tmp_path / "repo"
    write(root, FAKE_PACKAGE)
    for command in (["init", "-q"], ["add", "."],
                    ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "start"]):
        subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)
    monkeypatch.setattr(devtools, "REPO", root)
    monkeypatch.setattr(devtools, "find_python", lambda: sys.executable)
    monkeypatch.setattr(devtools, "output_dir", lambda tool: Path(tempfile.mkdtemp(prefix=f"{tool}-", dir=tmp_path)))
    monkeypatch.setattr(devtools, "lock_dir", lambda: tmp_path / "locks")
    return root


def make_dir(path):
    path.mkdir()
    return path


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = text.strip("\n").splitlines()
        indent = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
        path.write_text("\n".join(line[indent:] for line in lines) + "\n", encoding="utf-8")


# =============================================================================
# devtools.py
# =============================================================================

@pytest.fixture
def windows_child(monkeypatch):
    """Simulate Windows locally. No real process or blocking wait is allowed."""
    child = Mock(pid=12345)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("pytest", 1), 1]
    taskkill = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(devtools, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(devtools, "subprocess", SimpleNamespace(
        Popen=Mock(return_value=child), run=taskkill, TimeoutExpired=subprocess.TimeoutExpired,
        DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT))
    return child, taskkill


@pytest.mark.parametrize("error, reason", [
    (PermissionError("access denied"), "access denied"),
    (FileNotFoundError("missing program"), "missing program"),
    (subprocess.TimeoutExpired("taskkill", 5), "timed out"),
    (None, "128"),
])
def test_windows_taskkill_failure(windows_child, tmp_path, capsys, error, reason):
    child, taskkill = windows_child
    taskkill.side_effect = error
    taskkill.return_value = subprocess.CompletedProcess([], 128)
    assert devtools.run_logged(["pytest"], tmp_path / "log", timeout=1) is None
    taskkill.assert_called_once()
    assert taskkill.call_args.args[0] == ["taskkill", "/F", "/T", "/PID", "12345"]
    assert 0 < taskkill.call_args.kwargs["timeout"] <= 10
    child.kill.assert_called_once_with()
    assert child.wait.call_count == 2
    assert 0 < child.wait.call_args.kwargs["timeout"] <= 10
    warning = capsys.readouterr().err
    assert "12345" in warning and "taskkill" in warning and reason in warning


def test_windows_taskkill_success(windows_child, capsys):
    child, taskkill = windows_child
    child.wait.side_effect = [1]
    devtools.kill_tree(child)
    taskkill.assert_called_once()
    assert 0 < child.wait.call_args.kwargs["timeout"] <= 10
    child.kill.assert_not_called()
    assert not capsys.readouterr().err


def test_windows_wait_stays_bounded_after_taskkill(windows_child, capsys):
    child, _ = windows_child
    # Even a successful taskkill may leave a running child. Fail on any extra wait.
    child.wait.side_effect = [subprocess.TimeoutExpired("pytest", 5)] * 2
    devtools.kill_tree(child)
    child.kill.assert_called_once_with()
    assert 1 <= child.wait.call_count <= 2
    assert all(0 < call.kwargs["timeout"] <= 10 for call in child.wait.call_args_list)
    warning = capsys.readouterr().err
    assert "12345" in warning and "timed out" in warning


@pytest.mark.parametrize("exit_during", ["taskkill", "kill", "still running"])
def test_windows_exit_race_on_ctrl_c(windows_child, tmp_path, capsys, exit_during):
    child, taskkill = windows_child
    child.wait.side_effect = [KeyboardInterrupt(), 0]
    taskkill.side_effect = PermissionError("tree denied")
    child.kill.side_effect = PermissionError("handle denied")
    child.poll.side_effect = [None, 0 if exit_during == "taskkill" else None,
                              0 if exit_during == "kill" else None]
    with pytest.raises(KeyboardInterrupt):
        devtools.run_logged(["pytest"], tmp_path / "log")
    assert child.kill.call_count == int(exit_during != "taskkill")
    warning = capsys.readouterr().err
    assert "12345" in warning and "tree denied" in warning
    assert ("handle denied" in warning) == (exit_during == "still running")


def test_posix_kills_the_process_group(monkeypatch):
    child = Mock(pid=12345)
    killpg = Mock()
    monkeypatch.setattr(devtools, "os", SimpleNamespace(name="posix", killpg=killpg))
    monkeypatch.setattr(devtools, "signal", SimpleNamespace(SIGKILL=9))
    devtools.kill_tree(child)
    killpg.assert_called_once_with(child.pid, 9)
    child.wait.assert_called_once_with()


# =============================================================================
# check.py
# =============================================================================

@pytest.mark.slow
def test_check_prints_every_failure_in_full(repo, capsys):
    write(repo, {"tests/test_bad.py": """
        def test_first():
            assert [1, 2] == [1, 3], "first message"


        def test_second():
            raise RuntimeError("second message")
        """})
    assert check.main(["quick", "tests"]) == check.FAILED
    out = capsys.readouterr().out
    assert "2 passed, 2 failed" in out
    assert "first message" in out and "assert [1, 2] == [1, 3]" in out and "second message" in out
    assert "FAILED" in out.splitlines()[-1] and "logs:" in out.splitlines()[-1]


@pytest.mark.slow
def test_check_does_not_take_skipped_gpu_tests_for_a_pass(repo, capsys):
    write(repo, {"tests/test_card.py": """
        import pytest


        @pytest.mark.gpu
        def test_card():
            pytest.skip("CuPy found no CUDA devices")
        """})
    assert check.main(["quick", "tests", "--gpu"]) == check.INCOMPLETE
    out = capsys.readouterr().out
    assert "GPU TESTS DID NOT RUN" in out and "CuPy found no CUDA devices" in out
    assert "PASSED" not in out


@pytest.mark.parametrize("code, junit, verdict", [
    (0, '<testsuite><testcase classname="a" name="b"/></testsuite>', check.OK),
    (1, '<testsuite><testcase classname="a" name="b"/></testsuite>', check.FAILED),
    (0, "<testsuite/>", check.FAILED),
    (0, "<testsuite><testcase", check.FAILED),
    (0, None, check.FAILED),
    (3, None, check.FAILED),
    (5, "<testsuite/>", check.FAILED),
], ids=["passed", "exit code only", "no tests", "cut file", "no file", "crash", "none selected"])
def test_check_verdict(code, junit, verdict, tmp_path):
    log, results = tmp_path / "x.log", tmp_path / "x.xml"
    log.write_text("log", encoding="utf-8")
    if junit is not None:
        results.write_text(junit, encoding="utf-8")
    assert check.Check.judge(code, results, log, check.FAST)[0] == verdict


@pytest.mark.slow
def test_check_notices_edits_during_the_run(repo, capsys):
    # The test itself edits the library, as an agent could while the tests run.
    write(repo, {"tests/test_edit.py": f"""
        def test_edit():
            open(r"{repo / 'lunarlearn' / 'half.py'}", "a").write("# edited")
        """})
    assert check.main(["quick", "tests/test_edit.py"]) == check.FAILED
    assert "files changed during the run" in capsys.readouterr().out


@pytest.mark.slow
def test_check_ruff_counts_only_new_problems(repo, tmp_path, capsys):
    pytest.importorskip("ruff")
    runner = check.Check(sys.executable, make_dir(tmp_path / "out"))
    write(repo, {"lunarlearn/half.py": "def half(x):\n    return x / two\n"})
    runner.ruff()
    assert runner.codes == [check.FAILED]
    assert "lunarlearn/half.py:2 F821" in runner.reports[0]


@pytest.mark.slow
def test_quick_check_includes_ruff(repo, capsys):
    pytest.importorskip("ruff")
    write(repo, {"tests/test_unused.py": "import os\n\n\ndef test_fine():\n    assert True\n"})
    assert check.main(["quick", "tests/test_unused.py"]) == check.FAILED
    out = capsys.readouterr().out
    assert "1 passed, 0 failed" in out and "tests/test_unused.py:1 F401" in out


@pytest.mark.slow
def test_quick_check_runs_slow_tests_on_request(repo, capsys):
    write(repo, {"tests/test_long.py": """
        import pytest


        @pytest.mark.slow
        def test_long():
            assert False, "slow failure"


        def test_short():
            assert True
        """})
    assert check.main(["quick", "tests/test_long.py"]) == check.OK
    out = capsys.readouterr().out
    assert f"python {sys.executable}" in out and "CPU slow" not in out
    assert check.main(["quick", "tests/test_long.py", "--slow"]) == check.FAILED
    out = capsys.readouterr().out
    assert "1 passed, 0 failed" in out and "0 passed, 1 failed" in out and "slow failure" in out


def test_check_rejects_wrong_arguments(repo):
    assert check.main(["quick", "tests/missing.py"]) == check.BROKEN
    with pytest.raises(SystemExit):
        check.main(["full", "--", "-k", "half"])


# =============================================================================
# mutate.py
# =============================================================================

def faults_file(tmp_path, *faults, tests="tests"):
    text = f"tests = ['{tests}']\n"
    for name, old, new in faults:
        text += f"[[fault]]\nname = '{name}'\nfile = 'lunarlearn/half.py'\nold = '''{old}'''\nnew = '''{new}'''\n"
    path = tmp_path / "faults.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.slow
def test_mutate_tells_the_results_apart(repo, tmp_path, capsys):
    write(repo, {"tests/test_half.py": FAKE_PACKAGE["tests/test_half.py"].replace(
        "assert half(3) == 1.5", "assert half(3) == 1.5 or half(3) == 0")})
    path = faults_file(tmp_path, ("wrong result", "x / 2", "x * 2"), ("unnoticed", "half of x", "half x"),
                       ("syntax", "x / 2", "x / (2"), ("import", "def half", "import missing\ndef half"),
                       ("fixture only", "return x / 2", "return 0 if x == 3 else 1 / 0"))
    before = (repo / "lunarlearn/half.py").read_bytes()
    assert mutate.main([path]) == 1
    status = {line[15:].strip(): line[:15].strip() for line in capsys.readouterr().out.splitlines()
              if line[:1].strip() and line[15:].strip() in ("wrong result", "unnoticed", "syntax", "import", "fixture only")}
    assert status == {"wrong result": mutate.DETECTED, "unnoticed": mutate.MISSED, "syntax": mutate.IMPORT,
                      "import": mutate.IMPORT, "fixture only": mutate.ERROR}
    assert (repo / "lunarlearn/half.py").read_bytes() == before


@pytest.mark.slow
def test_mutate_runs_the_default_tests_for_what_the_first_tests_miss(repo, tmp_path, capsys, monkeypatch):
    write(repo, {"tests/test_label.py": """
        from lunarlearn.half import label


        def test_label():
            assert label().endswith("of x")
        """})
    path = tmp_path / "faults.toml"
    faults_file(tmp_path, ("first", "x / 2", "x * 2"), ("second", "half of x", "half x"), ("nobody", "half of x", "all of x"))
    path.write_text(path.read_text(encoding="utf-8").replace("file =", "tests = ['tests/test_half.py']\nfile ="),
                    encoding="utf-8")
    ran, original = [], mutate.Runner.pytest

    def recorded(self, root, tests, marker, stop=True):
        ran.append((tests, stop))
        return original(self, root, tests, marker, stop)

    monkeypatch.setattr(mutate.Runner, "pytest", recorded)
    assert mutate.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "detected: 2" in out and "NOT DETECTED: 1 (nobody)" in out and "test_label::test_label" in out
    # Three faults start with their own file. Only the two that it misses need the whole directory.
    assert ran.count((("tests/test_half.py",), True)) == 3 and ran.count((("tests",), True)) == 2


@pytest.mark.slow
def test_mutate_stops_a_test_that_hangs(repo, tmp_path, capsys, monkeypatch):
    stopped = []
    kill_tree = devtools.kill_tree

    def checked_cleanup(process):
        # Rescue the test suite if cleanup regresses, but fail the test in that case.
        def rescue_child():
            stopped.append("rescue needed")
            process.kill()

        rescue = Timer(25, rescue_child)
        rescue.start()
        try:
            kill_tree(process)
            stopped.append((process.pid, process.poll()))
        finally:
            rescue.cancel()
            rescue.join(2)
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    monkeypatch.setattr(devtools, "kill_tree", checked_cleanup)
    monkeypatch.setattr(mutate, "max", lambda low, seconds: 3, raising=False)
    path = faults_file(tmp_path, ("endless", "return x / 2", "while True: pass"))
    monkeypatch.setattr(mutate.Runner, "import_error", lambda *args: None)
    assert mutate.main([path, "--jobs", "1"]) == 1
    assert "TIMEOUT: 1 (endless)" in capsys.readouterr().out
    assert len(stopped) == 1
    pid, code = stopped[0]
    assert code is not None, stopped
    print(f"Child PID {pid} exited with code {code} before rescue")


@pytest.mark.parametrize("fault, message", [
    (("absent", "x / 3", "x"), "occurs 0 times"),
    (("ambiguous", "half", "third"), "occurs 2 times"),
    (("no change", "x / 2", "x / 2"), "equal to `new`"),
])
def test_mutate_rejects_a_fault_that_does_not_fit(fault, message, repo, tmp_path, capsys):
    assert mutate.main([faults_file(tmp_path, fault)]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.slow
def test_mutate_needs_passing_tests_first(repo, tmp_path, capsys):
    write(repo, {"tests/test_bad.py": "def test_bad():\n    assert False\n"})
    assert mutate.main([faults_file(tmp_path, ("any", "x / 2", "x"))]) == 2
    assert "do not pass before any fault" in capsys.readouterr().err


@pytest.mark.slow
def test_mutate_patch_with_xfail(repo, tmp_path, capsys):
    # The library has a bug that a strict xfail records. The fault breaks the fixed code.
    write(repo, {"lunarlearn/half.py": "def half(x):\n    return x / 3\n", "tests/test_half.py": """
        import pytest

        from lunarlearn.half import half


        @pytest.mark.xfail(strict=True, reason="K-000")
        def test_half():
            assert half(3) == 1.5
        """})
    patch = tmp_path / "fix.diff"
    patch.write_bytes(b"--- a/lunarlearn/half.py\r\n+++ b/lunarlearn/half.py\r\n@@ -1,2 +1,2 @@\r\n"
                      b" def half(x):\r\n-    return x / 3\r\n+    return x / 2\r\n")
    path = faults_file(tmp_path, ("back", "x / 2", "x / 4"))
    assert mutate.main([path, "--patch", str(patch)]) == 0
    assert "detected: 1" in capsys.readouterr().out


@pytest.mark.parametrize("preset", [None, "chosen"])
def test_test_processes_get_a_writable_kernel_cache(preset, repo, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if preset:
        monkeypatch.setenv("CUPY_CACHE_DIR", preset)
    else:
        monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    expected = preset or str(tmp_path / "lunarlearn-tools" / "cupy_cache")
    used = []

    def run_logged(command, log, env=None, **_):
        used.append(env["CUPY_CACHE_DIR"])
        return 0

    monkeypatch.setattr(devtools, "run_logged", run_logged)
    check.Check(sys.executable, tmp_path).suite("GPU", check.GPU)
    assert used == [expected]
    # `environment` reads nothing from the runner itself.
    assert mutate.Runner.environment(None, tmp_path)["CUPY_CACHE_DIR"] == expected
    assert preset or Path(expected).is_dir()


def test_mutate_checks_the_origin_of_the_package(tmp_path):
    with pytest.raises(devtools.ToolError, match="instead of the copy"):
        mutate.Runner.check_origin(tmp_path / "copy", str(tmp_path / "repo/lunarlearn/__init__.py"))


# =============================================================================
# context.py
# =============================================================================

@pytest.fixture
def docs(tmp_path, monkeypatch):
    write(tmp_path / "docs", {
        "PLAN.md": """
            # Plan
            ## 5. Templates
            intro of 5
            ### 5.1. T
            ```bash
            # not a heading
            ```
            end of 5.1
            ## 6. Queue
            #### F6.6 — first, K-002–K-004 and D-001
            text
            #### F6.6a — second
            """,
        "STATUS.md": "## 4. Decisions\n| D-001 | whole | row |\n| K-002 | a |\n| K-003 | mentions K-004 |\n",
        "archive/F1.md": "| K-004 | archived |\n",
    })
    monkeypatch.setattr(context, "DOCS", tmp_path / "docs")


def test_context_prints_whole_entries_and_sections(docs, capsys):
    assert context.main(["plan:5.1", "plan:5/intro", "K-002..K-004", "D-001"]) == 0
    out = capsys.readouterr().out
    assert "# not a heading\n```\nend of 5.1" in out and out.count("5.1. T") == 1
    assert "| D-001 | whole | row |" in out and "docs/archive/F1.md:1" in out
    assert context.main(["plan:F6.6", "--refs"]) == 0
    out = capsys.readouterr().out
    assert "F6.6a" not in out and all(f"| {name} |" in out for name in ("K-002", "K-003", "K-004", "D-001"))


@pytest.mark.parametrize("item", ["K-005", "K-003..K-005", "plan:F6", "plan:", "status:9", "D001"])
def test_context_reports_what_is_missing(docs, item, capsys):
    assert context.main(["D-001", item]) == 1
    captured = capsys.readouterr()
    assert "| D-001 |" in captured.out and "context:" in captured.err


# =============================================================================
# compare.py
# =============================================================================

def test_compare_is_exact(lunar):
    import numpy as np

    def same(a, b):
        return compare.difference(list(compare.flatten(a)), list(compare.flatten(b))) is None

    x = np.array([1.0, np.nan, 0.0])
    assert same([x, {"a": 1}], [x.copy(), {"a": 1}])
    assert same(lunar.Tensor(x), lunar.Tensor(x))
    assert not same(x, np.array([1.0, np.nan, -0.0]))
    assert not same(x, np.nextafter(x, 2))
    assert not same(x, x.astype("float32"))
    assert not same(x, x[None])
    assert not same(x, lunar.Tensor(x))
    assert not same(x, list(x))
    assert not same(1, 1.0)
    with pytest.raises(TypeError, match="cannot compare"):
        same(object(), object())


def test_compare_does_not_call_noise_a_change():
    # Times of one version in new processes: some start in a slow mode of the allocator.
    noise = [1.36, 2.06, 1.36, 2.01, 2.24, 1.38, 2.07, 2.16]
    assert "NOT CLEAR" in compare.judge_times(noise, noise[1:] + [1.37])
    assert "+100.0%, clear" in compare.judge_times(noise, [2 * t for t in noise])
    assert "-50.0%, clear" in compare.judge_times(noise, [t / 2 for t in noise])
    # The medians improve, but the fastest process got slower: one measurement of K-829.
    assert "NOT CLEAR" in compare.judge_times([1.0, 1.5, 1.6, 1.7, 1.7], [1.32, 1.32, 1.33, 1.34, 1.35])


def test_only_one_measurement_at_a_time(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(devtools, "lock_dir", lambda: tmp_path)
    with devtools.running("check", ("compare",)), devtools.running("mutate", ("compare",)):
        with pytest.raises(devtools.ToolError, match="is running now"):
            with devtools.running("compare", ("check", "mutate", "compare")):
                pass
    # A file left by a killed process holds no lock, so it blocks nothing.
    (tmp_path / "check-1-1.lock").touch()
    with devtools.running("compare", ("check", "mutate", "compare")):
        with pytest.raises(devtools.ToolError, match="compare.py is running now"):
            with devtools.running("check", ("compare",)):
                pass
    assert not list(tmp_path.iterdir())


def test_full_check_and_mutate_do_not_run_together(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(devtools, "lock_dir", lambda: tmp_path)
    # A refused check must not leave an empty directory that looks like the newest log.
    monkeypatch.setattr(devtools, "output_dir", lambda tool: pytest.fail("created a directory of logs"))
    with devtools.running("mutate", ()):
        assert check.main(["full"]) == check.BROKEN
        assert "mutate.py is running now" in capsys.readouterr().err
    with devtools.running("check full", ()):
        assert mutate.main(["faults.toml"]) == 2
        assert "check.py full is running now" in capsys.readouterr().err
        with pytest.raises(devtools.ToolError, match="check.py full is running now"):
            with devtools.running("compare", ("check", "mutate", "compare")):
                pass
    # A quick check may run next to mutate.py, also while the agent repairs a test.
    with devtools.running("check quick", ("compare",)), devtools.running("mutate", ("compare", "check full")):
        pass


class SlowVersion:
    """Stands for a version whose process takes a given time on a fake clock."""

    label = "fake"

    def __init__(self, clock, seconds):
        self.clock, self.seconds = clock, seconds

    def start(self, cases_file, device):
        self.clock[0] += self.seconds
        return ["case"]

    def stop(self):
        pass


@pytest.mark.parametrize("seconds, limit, processes", [(1, 100, 8), (10, 130, 6), (30, 100, None)])
def test_compare_keeps_the_time_limit(seconds, limit, processes, monkeypatch, capsys):
    clock = [0.0]
    monkeypatch.setattr(compare, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: clock[0])}))
    monkeypatch.setattr(compare, "measure", lambda *args: 1.0)
    monkeypatch.setattr(compare, "results_twice", lambda *args: ([], []))
    versions = [SlowVersion(clock, seconds), SlowVersion(clock, seconds)]
    args = type("Args", (), {"processes": 8, "min_ms": 20})
    if processes is None:
        with pytest.raises(devtools.ToolError, match="smaller inputs"):
            compare.compare(versions, None, "cpu", args, devtools.REPO, limit)
    else:
        assert compare.compare(versions, None, "cpu", args, devtools.REPO, limit)
        assert f"of {processes} processes" in capsys.readouterr().out
    assert clock[0] <= limit
