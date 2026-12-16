"""Run LunarLearn commands on a remote GPU pod over SSH.

The coding agent works on the local machine. This script copies the local
working tree to the pod and runs commands there. The tree may include
uncommitted changes. The pod is a plain runner: git, commits and reports stay
on the local machine. Usage and rules: AGENTS.md section 4.1 and
docs/REMOTE_GPU.md.

Commands:
    check                  test the connection and print GPU, Python and CuPy info
    setup                  sync, then install or update the environment on the pod
    sync                   mirror the working tree to <root>/LunarLearn
    run -- CMD...          sync, then run CMD in the mirror and stream its output
    start NAME -- CMD...   sync, then run CMD in the background from a snapshot
    status                 list background runs
    log NAME [--tail N]    print the end of a background run's log
    stop NAME              stop a background run

Settings (environment variables):
    LUNAR_GPU_HOST   SSH host alias of the pod (default: lunarlearn-gpu)
    LUNAR_GPU_ROOT   persistent directory on the pod (default: /workspace)
    LUNAR_GPU_SSH    SSH client command (default: ssh); a hook for testing the script

Only the Python standard library is used, so any Python 3.10+ can run it.
"""

import argparse
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile

HOST = os.environ.get("LUNAR_GPU_HOST", "lunarlearn-gpu")
ROOT = os.environ.get("LUNAR_GPU_ROOT", "/workspace").rstrip("/")
SSH = shlex.split(os.environ.get("LUNAR_GPU_SSH", "ssh"))

MIRROR = f"{ROOT}/LunarLearn"    # copy of the local working tree, replaced on every sync
RUNS = f"{ROOT}/runs"            # one directory per background run, kept across syncs
ENV_FILE = f"{ROOT}/lunarlearn-env.sh"  # written by scripts/remote_gpu_setup.sh

# Never sent to the pod: owner's scratch file (AGENTS.md section 6) and OS litter.
EXCLUDED = {"lunarlearn/tekst.txt"}
EXCLUDED_NAMES = {".DS_Store"}

RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


# =============================================================================
# SSH and the local working tree
# =============================================================================

def ssh(script, stdin_bytes=None):
    """Run a bash script on the pod and return its exit code.

    Output is streamed to the local terminal. BatchMode makes SSH fail instead
    of asking for a password or passphrase, which an agent cannot type.
    """
    cmd = SSH + ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", HOST,
                 "bash -c " + shlex.quote(script)]
    try:
        result = subprocess.run(cmd, input=stdin_bytes)
    except FileNotFoundError:
        sys.exit(f"remote_gpu: SSH client {SSH[0]!r} not found. Install OpenSSH or set LUNAR_GPU_SSH.")
    if result.returncode == 255:
        print(f"remote_gpu: SSH to {HOST!r} failed (exit 255). Is the pod running and is "
              f"~/.ssh/config up to date? See docs/REMOTE_GPU.md.", file=sys.stderr)
    return result.returncode


def repo_root():
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("remote_gpu: run this script inside the LunarLearn git repository.")
    return out.stdout.strip()


def working_tree_files(root):
    """Tracked and untracked files that git does not ignore, as they are on disk now."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=root, capture_output=True, check=True)
    names = sorted({n for n in out.stdout.decode("utf-8").split("\0") if n})
    # A tracked file deleted in the working tree is still listed by --cached: skip it.
    return [n for n in names
            if n not in EXCLUDED and os.path.basename(n) not in EXCLUDED_NAMES
            and os.path.isfile(os.path.join(root, n))]


def source_description(root):
    """One line naming the local commit and whether the tree had changes."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                           capture_output=True, text=True).stdout.strip()
    return f"{head} + uncommitted changes" if dirty else f"{head} (clean)"


def build_archive(root, files):
    """Pack the files into an in-memory .tar.gz with POSIX paths."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in files:
            tar.add(os.path.join(root, name), arcname=name, recursive=False)
    return buffer.getvalue()


# =============================================================================
# Commands
# =============================================================================

def cmd_sync():
    """Replace the mirror on the pod with the local working tree.

    The mirror is deleted first, so files removed locally disappear there too.
    Background runs use their own snapshot, so a sync never changes their code.
    """
    root = repo_root()
    files = working_tree_files(root)
    archive = build_archive(root, files)
    source = source_description(root)
    script = f"""
set -euo pipefail
rm -rf {MIRROR}
mkdir -p {MIRROR}
tar -xzf - -C {MIRROR}
printf '%s\\n' {shlex.quote(source)} > {MIRROR}/.remote_source
"""
    code = ssh(script, stdin_bytes=archive)
    if code == 0:
        print(f"remote_gpu: synced {len(files)} files ({len(archive) / 1e6:.1f} MB), source {source}",
              file=sys.stderr)
    return code


def env_prelude():
    """Bash lines that load the pod environment, or fail with a clear message."""
    return f"""
set -euo pipefail
if [ ! -f {ENV_FILE} ]; then
  echo "remote_gpu: {ENV_FILE} is missing. Run: python scripts/remote_gpu.py setup" >&2
  exit 3
fi
source {ENV_FILE}
"""


def cmd_check():
    """Print what the agent needs to record: GPU, driver, Python, CuPy and running jobs."""
    script = env_prelude() + f"""
echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
echo "== Python, CuPy and PyTorch"
python - <<'EOF'
import sys
print("python", sys.version.split()[0])
import cupy
props = cupy.cuda.runtime.getDeviceProperties(0)
print("cupy", cupy.__version__, "| CUDA runtime", cupy.cuda.runtime.runtimeGetVersion(),
      "| device", props["name"].decode(), "| compute capability", f"{{props['major']}}.{{props['minor']}}")
x = cupy.ones((256, 256), dtype=cupy.float16)
print("float16 matmul ok:", float((x @ x)[0, 0]) == 256.0)
import torch
print("torch", torch.__version__)
EOF
echo "== Mirror"
cat {MIRROR}/.remote_source 2>/dev/null || echo "no mirror yet"
echo "== Disk"
df -h {ROOT} | tail -n 1
echo "== Running background jobs"
running=0
for dir in {RUNS}/*/; do
  [ -f "$dir/pid" ] || continue
  if [ ! -f "$dir/exit_code" ] && kill -0 "$(cat "$dir/pid")" 2>/dev/null; then
    echo "$(basename "$dir")"; running=1
  fi
done
[ "$running" = 1 ] || echo "none"
"""
    return ssh(script)


def cmd_setup():
    """Sync, then run scripts/remote_gpu_setup.sh on the pod. Safe to repeat."""
    code = cmd_sync()
    if code != 0:
        return code
    return ssh(f"set -euo pipefail; bash {MIRROR}/scripts/remote_gpu_setup.sh {shlex.quote(ROOT)}")


def cmd_run(command, sync=True):
    """Run a command in the mirror and return its exit code."""
    if sync:
        code = cmd_sync()
        if code != 0:
            return code
    return ssh(env_prelude() + f"cd {MIRROR}\n{shlex.join(command)}\n")


def cmd_start(name, command):
    """Start a background run that survives the SSH session.

    The mirror is copied to <runs>/NAME/src and the command runs there with
    PYTHONPATH pointing at that copy, so later syncs do not change its code.
    Output goes to <runs>/NAME/log.txt; the exit code to <runs>/NAME/exit_code.
    """
    check_name(name)
    code = cmd_sync()
    if code != 0:
        return code
    run_dir = f"{RUNS}/{name}"
    inner = f"{shlex.join(command)}; echo $? > {run_dir}/exit_code"
    script = env_prelude() + f"""
if [ -e {run_dir} ]; then
  echo "remote_gpu: run '{name}' already exists. Choose another name." >&2
  exit 3
fi
mkdir -p {run_dir}
cp -a {MIRROR} {run_dir}/src
cp {MIRROR}/.remote_source {run_dir}/source.txt
printf '%s\\n' {shlex.quote(shlex.join(command))} > {run_dir}/command.txt
date -u +%Y-%m-%dT%H:%M:%SZ > {run_dir}/started
cd {run_dir}/src
# setsid puts the job in its own process group, so `stop` can end all of it.
PYTHONPATH={run_dir}/src setsid nohup bash -c {shlex.quote(inner)} > {run_dir}/log.txt 2>&1 < /dev/null &
echo $! > {run_dir}/pid
echo "remote_gpu: started '{name}' (pid $!). Follow it with: python scripts/remote_gpu.py log {name}"
"""
    return ssh(script)


def cmd_status():
    script = f"""
set -uo pipefail
shopt -s nullglob
printf '%-28s %-10s %-22s %s\\n' NAME STATE STARTED COMMAND
for dir in {RUNS}/*/; do
  name=$(basename "$dir")
  if [ -f "$dir/exit_code" ]; then
    code=$(cat "$dir/exit_code")
    if [ "$code" = stopped ]; then state=stopped; else state="exit $code"; fi
  elif [ -f "$dir/pid" ] && kill -0 "$(cat "$dir/pid")" 2>/dev/null; then state=running
  else state=killed
  fi
  printf '%-28s %-10s %-22s %s\\n' "$name" "$state" "$(cat "$dir/started" 2>/dev/null)" "$(cat "$dir/command.txt" 2>/dev/null)"
done
"""
    return ssh(script)


def cmd_log(name, tail):
    check_name(name)
    run_dir = f"{RUNS}/{name}"
    return ssh(f"set -euo pipefail; echo \"source: $(cat {run_dir}/source.txt)\"; tail -n {tail} {run_dir}/log.txt")


def cmd_stop(name):
    check_name(name)
    run_dir = f"{RUNS}/{name}"
    script = f"""
set -uo pipefail
pid=$(cat {run_dir}/pid) || exit 3
if [ -f {run_dir}/exit_code ]; then echo "remote_gpu: '{name}' already finished"; exit 0; fi
kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
echo stopped > {run_dir}/exit_code
echo "remote_gpu: stopped '{name}'"
"""
    return ssh(script)


def check_name(name):
    if not RUN_NAME.match(name):
        sys.exit(f"remote_gpu: invalid run name {name!r}. Use letters, digits, '.', '_' and '-' "
                 f"(at most 64 characters), e.g. F3.13-noamp.")


# =============================================================================
# Command line
# =============================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="test the connection and print GPU, Python and CuPy info")
    sub.add_parser("setup", help="sync, then install or update the environment on the pod")
    sub.add_parser("sync", help="mirror the working tree to the pod")
    run = sub.add_parser("run", help="sync, then run a command in the mirror")
    run.add_argument("--no-sync", action="store_true", help="skip the sync before the command")
    run.add_argument("cmd", nargs=argparse.REMAINDER, help="command after --")
    start = sub.add_parser("start", help="sync, then start a background run")
    start.add_argument("name")
    start.add_argument("cmd", nargs=argparse.REMAINDER, help="command after --")
    sub.add_parser("status", help="list background runs")
    log = sub.add_parser("log", help="print the end of a background run's log")
    log.add_argument("name")
    log.add_argument("--tail", type=int, default=40)
    stop = sub.add_parser("stop", help="stop a background run")
    stop.add_argument("name")
    args = parser.parse_args(argv)

    if args.command in ("run", "start"):
        command = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not command:
            parser.error(f"{args.command}: give the command after --, e.g. -- pytest -m gpu -q")

    if args.command == "check":
        return cmd_check()
    if args.command == "setup":
        return cmd_setup()
    if args.command == "sync":
        return cmd_sync()
    if args.command == "run":
        return cmd_run(command, sync=not args.no_sync)
    if args.command == "start":
        return cmd_start(args.name, command)
    if args.command == "status":
        return cmd_status()
    if args.command == "log":
        return cmd_log(args.name, args.tail)
    return cmd_stop(args.name)


if __name__ == "__main__":
    sys.exit(main())
