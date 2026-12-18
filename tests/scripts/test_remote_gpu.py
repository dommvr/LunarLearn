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
