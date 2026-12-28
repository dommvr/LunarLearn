"""Run LunarLearn commands on a remote GPU pod over SSH.

The coding agent works on the local machine. This script copies the local
working tree to the pod and runs commands there. The tree may include
uncommitted changes. The pod is a plain runner: git, commits and reports stay
on the local machine. Usage and rules: AGENTS.md section 4.1 and
docs/REMOTE_GPU.md.

The pod is started and stopped outside this script, through the RunPod MCP
server. Each start may give the pod a new public IP and SSH port, so the agent
reads them with MCP and stores them with `pod --address`. The local state
lives in .remote_gpu/ (ignored by git): state.json with the pod id and
address, and known_hosts with the pod's SSH host key.

Commands:
    pod [--id ID] [--address IP PORT]
                           show or set the pod id and its current SSH address
    check [--wait SEC]     test the connection and print GPU, Python and CuPy info;
                           --wait retries the connection for up to SEC seconds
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
import datetime
import functools
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time

HOST = os.environ.get("LUNAR_GPU_HOST", "lunarlearn-gpu")
ROOT = os.environ.get("LUNAR_GPU_ROOT", "/workspace").rstrip("/")
SSH = shlex.split(os.environ.get("LUNAR_GPU_SSH", "ssh"))

MIRROR = f"{ROOT}/LunarLearn"    # copy of the local working tree, replaced on every sync
RUNS = f"{ROOT}/runs"            # one directory per background run, kept across syncs
ENV_FILE = f"{ROOT}/lunarlearn-env.sh"  # written by scripts/remote_gpu_setup.sh
CGROUP = "/sys/fs/cgroup"        # CPU limit of the pod's container

# Never sent to the pod: owner's scratch file (AGENTS.md section 6) and OS litter.
EXCLUDED = {"lunarlearn/tekst.txt"}
EXCLUDED_NAMES = {".DS_Store"}

RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
POD_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
HOSTNAME = re.compile(r"^[A-Za-z0-9.:-]{1,253}$")

STATE_DIR = ".remote_gpu"  # in the repository root, ignored by git


# =============================================================================
# Local state: pod id and current address
# =============================================================================

def state_path(name):
    path = os.path.join(repo_root(), STATE_DIR)
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, name)


def load_state():
    try:
        with open(state_path("state.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save_state(state):
    with open(state_path("state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")


def describe_target(state):
    pod = state.get("pod_id") or "not set (owner: python scripts/remote_gpu.py pod --id <ID>)"
    if state.get("host"):
        address = f"{state['host']}:{state['port']} (set {state.get('updated', '?')})"
    else:
        address = f"HostName and Port of {HOST!r} in ~/.ssh/config"
    return f"pod {pod}, address {address}"


# =============================================================================
# SSH and the local working tree
# =============================================================================

def ssh_command(script):
    """The ssh argument list that runs a bash script on the pod.

    The alias in ~/.ssh/config gives the user and the key. The address saved
    with `pod --address` overrides HostName and Port, because options on the
    command line take precedence over the config file. BatchMode makes SSH
    fail instead of asking for a password, which an agent cannot type.
    """
    state = load_state()
    known_hosts = state_path("known_hosts").replace("\\", "/")
    # Git's MSYS ssh can misread embedded double quotes in Windows argv.
    # Escape spaces for the SSH config parser, which accepts a list of files.
    known_hosts = known_hosts.replace(" ", "\\ ")
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
               "-o", "StrictHostKeyChecking=accept-new",
               "-o", f"UserKnownHostsFile={known_hosts}"]
    if state.get("host"):
        options += ["-o", f"HostName={state['host']}", "-o", f"Port={state['port']}"]
    return SSH + options + [HOST, "bash -c " + shlex.quote(script)]


def ssh(script, stdin_bytes=None):
    """Run a bash script on the pod, stream its output and return its exit code."""
    try:
        result = subprocess.run(ssh_command(script), input=stdin_bytes)
    except FileNotFoundError:
        sys.exit(f"remote_gpu: SSH client {SSH[0]!r} not found. Install OpenSSH or set LUNAR_GPU_SSH.")
    if result.returncode == 255:
        print(f"remote_gpu: SSH failed (exit 255) for {describe_target(load_state())}. "
              f"Is the pod running? After a start, save its address with "
              f"`python scripts/remote_gpu.py pod --address IP PORT` (AGENTS.md section 4.1).",
              file=sys.stderr)
    return result.returncode


def wait_for_ssh(timeout):
    """Retry a no-op SSH command until it succeeds or `timeout` seconds pass.

    A pod reported as running by RunPod may need a minute more before its
    SSH server accepts connections.
    """
    deadline = time.monotonic() + timeout
    print(f"remote_gpu: waiting up to {timeout} s for SSH ...", file=sys.stderr)
    while True:
        probe = subprocess.run(ssh_command("true"), capture_output=True)
        if probe.returncode == 0:
            return 0
        if time.monotonic() >= deadline:
            sys.stderr.write(probe.stderr.decode("utf-8", errors="replace"))
            return probe.returncode
        time.sleep(10)


@functools.lru_cache(maxsize=1)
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


def blas_threads():
    """Bash lines that limit BLAS threads to the CPU time the container may use.

    A pod sees every CPU of its host, but its cgroup grants the time of fewer
    (e.g. 13.6 of 32). BLAS starts one thread per visible CPU, and threads that
    wait for CPU time hold up all the others. The limit is quota / period,
    rounded down so the threads never exceed it. Variables that are already set
    are kept, and without a limit nothing changes.
    """
    return f"""
cgroup={shlex.quote(CGROUP)}
cpu_quota=max
cpu_period=100000
if [ -r "$cgroup/cpu.max" ]; then  # cgroup v2: "<quota> <period>" or "max <period>"
  read -r cpu_quota cpu_period < "$cgroup/cpu.max" || true
elif [ -r "$cgroup/cpu/cpu.cfs_quota_us" ] && [ -r "$cgroup/cpu/cpu.cfs_period_us" ]; then  # v1, -1 = no limit
  cpu_quota=$(cat "$cgroup/cpu/cpu.cfs_quota_us")
  cpu_period=$(cat "$cgroup/cpu/cpu.cfs_period_us")
fi
if [ "$cpu_quota" != max ] && [ "$cpu_quota" -gt 0 ]; then
  cpu_threads=$((cpu_quota / cpu_period))  # integer division rounds down
  if [ "$cpu_threads" -lt 1 ]; then cpu_threads=1; fi
  export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS-$cpu_threads}}"
  export OMP_NUM_THREADS="${{OMP_NUM_THREADS-$cpu_threads}}"
  export MKL_NUM_THREADS="${{MKL_NUM_THREADS-$cpu_threads}}"
fi
"""


def env_prelude():
    """Bash lines that load the pod environment, or fail with a clear message.

    They also limit the BLAS threads, see `blas_threads`.
    """
    return f"""
set -euo pipefail
if [ ! -f {ENV_FILE} ]; then
  echo "remote_gpu: {ENV_FILE} is missing. Run: python scripts/remote_gpu.py setup" >&2
  exit 3
fi
source {ENV_FILE}
""" + blas_threads()


def cmd_pod(pod_id=None, address=None):
    """Show the target pod, or save its id (owner, once) and current address (agent, after a start).

    Saving an address resets known_hosts: the next connection trusts the key the
    pod presents then (trust on first use). A restarted pod may get both a
    new address and a new host key, because its container disk is reset.
    """
    state = load_state()
    if pod_id is not None:
        if not POD_ID.match(pod_id):
            sys.exit(f"remote_gpu: invalid pod id {pod_id!r}. Copy it from the RunPod console or MCP.")
        state["pod_id"] = pod_id
    if address is not None:
        host, port = address
        if not HOSTNAME.match(host):
            sys.exit(f"remote_gpu: invalid host {host!r}. Give the pod's public IP.")
        if not port.isdigit() or not 1 <= int(port) <= 65535:
            sys.exit(f"remote_gpu: invalid port {port!r}. Give the public port mapped to 22/tcp.")
        state.update(host=host, port=int(port),
                     updated=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        known_hosts = state_path("known_hosts")
        if os.path.exists(known_hosts):
            os.remove(known_hosts)
    if pod_id is not None or address is not None:
        save_state(state)
    print(f"remote_gpu: {describe_target(state)}")
    return 0


def cmd_check(wait=0):
    """Print what the agent needs to record: GPU, host CPU, driver, Python, CuPy and running jobs."""
    print(f"remote_gpu: {describe_target(load_state())}", file=sys.stderr)
    if wait > 0:
        code = wait_for_ssh(wait)
        if code != 0:
            print(f"remote_gpu: no SSH connection within {wait} s (exit {code}).", file=sys.stderr)
            return code
    script = env_prelude() + f"""
echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
echo "== Host CPU"
model=$(awk -F ': *' '/^model name[[:space:]]*:/ {{print $2; exit}}' /proc/cpuinfo 2>/dev/null) || model=
cores=$(nproc 2>/dev/null) || cores=
echo "model name: ${{model:-unknown}} | nproc: ${{cores:-unknown}}"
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
    pod = sub.add_parser("pod", help="show or set the pod id and its current SSH address")
    pod.add_argument("--id", dest="pod_id", help="RunPod pod id (set once by the owner)")
    pod.add_argument("--address", nargs=2, metavar=("IP", "PORT"),
                     help="public IP and the public port mapped to 22/tcp, read after each start")
    check = sub.add_parser("check", help="test the connection and print GPU, Python and CuPy info")
    check.add_argument("--wait", type=int, default=0, metavar="SEC",
                       help="retry the connection for up to SEC seconds first (after a pod start)")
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

    if args.command == "pod":
        return cmd_pod(args.pod_id, args.address)
    if args.command == "check":
        return cmd_check(args.wait)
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
