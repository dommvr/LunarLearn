"""Parse the remote GPU command with real SSH clients, without connecting."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import remote_gpu


def _ssh_clients():
    if os.name != "nt":
        return {"OpenSSH": shutil.which("ssh")}

    git = shutil.which("git")
    git_ssh = None
    if git:
        # PowerShell finds cmd/git.exe, Git Bash finds mingw64/bin/git.exe.
        root = Path(git).parents[1]
        if root.name.lower() in {"mingw64", "mingw32"}:
            root = root.parent
        git_ssh = root / "usr/bin/ssh.exe"
    return {
        "Windows OpenSSH": Path(os.environ["SystemRoot"]) / "System32/OpenSSH/ssh.exe",
        "Git for Windows": git_ssh,
    }


@pytest.mark.parametrize("client, executable", _ssh_clients().items())
@pytest.mark.parametrize("directory", ["repo", "repo  with spaces"])
def test_ssh_command(client, executable, directory, tmp_path, monkeypatch):
    if not executable or not Path(executable).is_file():
        pytest.skip(f"{client} is not installed")

    root = tmp_path / directory
    monkeypatch.setattr(remote_gpu, "repo_root", lambda: str(root))
    monkeypatch.setattr(remote_gpu, "SSH", [executable, "-G", "-F", "none"])
    monkeypatch.setattr(remote_gpu, "HOST", "test-pod")
    remote_gpu.save_state({"pod_id": "test", "host": "192.0.2.1", "port": 22114})

    result = subprocess.run(remote_gpu.ssh_command("true"), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "hostname 192.0.2.1" in lines
    assert "port 22114" in lines
    # ssh -G joins multiple files with one space. Two consecutive spaces
    # survive only if the parser kept the path as a single file name.
    expected = (root / ".remote_gpu" / "known_hosts").as_posix()
    assert f"userknownhostsfile {expected}" in lines


@pytest.mark.parametrize("available", [True, False])
def test_check_host_cpu(available, tmp_path, monkeypatch):
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not installed")

    if available:
        (tmp_path / "cpuinfo").write_text(
            "processor : 0\nmodel name\t: AMD EPYC 7352\nprocessor : 1\nmodel name : second CPU\n"
        )
    monkeypatch.setattr(remote_gpu, "load_state", lambda: {})
    monkeypatch.setattr(remote_gpu, "env_prelude", lambda: "set -euo pipefail\n")
    scripts = []
    monkeypatch.setattr(remote_gpu, "ssh", lambda script: scripts.append(script) or 0)
    assert remote_gpu.cmd_check() == 0

    # Run the check locally with stand-ins for the other pod diagnostics.
    stubs = """
nvidia-smi() { echo GPU; }
python() { echo versions; }
df() { echo disk; }
"""
    stubs += "nproc() { echo 13; }\n" if available else "nproc() { return 1; }\n"
    script = scripts[0].replace("/proc/cpuinfo", "cpuinfo")
    result = subprocess.run([bash, "-c", stubs + script], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    expected = "AMD EPYC 7352 | nproc: 13" if available else "unknown | nproc: unknown"
    assert f"model name: {expected}" in result.stdout.splitlines()
    assert "versions" in result.stdout.splitlines()


def _bash():
    if os.name != "nt":
        return shutil.which("bash")
    # System32/bash.exe starts WSL, so use the one that ships with Git.
    git = shutil.which("git")
    candidates = [parent / "bin/bash.exe" for parent in Path(git).parents] if git else []
    return next((str(path) for path in candidates if path.is_file()), None)


@pytest.mark.parametrize("files, preset, expected", [
    pytest.param({"cpu.max": "1360000 100000\n"}, {}, ("13", "13", "13"), id="v2"),
    pytest.param({"cpu.max": "max 100000\n"}, {}, (None, None, None), id="v2-unlimited"),
    pytest.param({"cpu.max": "50000 100000\n"}, {}, ("1", "1", "1"), id="v2-below-one"),
    pytest.param({"cpu/cpu.cfs_quota_us": "1360000\n", "cpu/cpu.cfs_period_us": "100000\n"}, {},
                 ("13", "13", "13"), id="v1"),
    pytest.param({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, {},
                 (None, None, None), id="v1-unlimited"),
    pytest.param({"cpu/cpu.cfs_quota_us": "190000\n", "cpu/cpu.cfs_period_us": "50000\n"}, {},
                 ("3", "3", "3"), id="v1-period"),
    pytest.param({}, {}, (None, None, None), id="no-cgroup"),
    pytest.param({"cpu.max": "1360000 100000\n"}, {"OMP_NUM_THREADS": "4"}, ("13", "4", "13"), id="v2-preset"),
    pytest.param({"cpu/cpu.cfs_quota_us": "1360000\n", "cpu/cpu.cfs_period_us": "100000\n"},
                 {"OPENBLAS_NUM_THREADS": "32", "MKL_NUM_THREADS": "2"}, ("32", "13", "2"), id="v1-preset"),
])
def test_blas_threads_follow_cgroup_limit(files, preset, expected, tmp_path, monkeypatch):
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not installed")
    cgroup = tmp_path / "cgroup dir"
    for name, content in files.items():
        path = cgroup / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
    env_file = tmp_path / "env.sh"
    env_file.write_bytes(b"export FROM_ENV_FILE=yes\n")
    monkeypatch.setattr(remote_gpu, "CGROUP", cgroup.as_posix())
    monkeypatch.setattr(remote_gpu, "ENV_FILE", env_file.as_posix())

    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    env = {name: value for name, value in os.environ.items() if name not in names} | preset
    result = subprocess.run([bash, "-c", remote_gpu.env_prelude() + "env\n"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert result.returncode == 0, result.stderr
    # A child process must see the variables, so read them from `env`.
    exported = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    assert exported["FROM_ENV_FILE"] == "yes"
    assert tuple(exported.get(name) for name in names) == expected
