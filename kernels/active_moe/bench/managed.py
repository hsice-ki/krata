"""Run a benchmark, and optionally the server it talks to, under one owner that always cleans up (Linux).

    python bench/managed.py [--gpu 0] [--lock-wait 600] [--timeout 1800] [--grace 30] \\
        [--server "engine args"] [--ready-url http://127.0.0.1:8130/v1/models] [--ready-timeout 300] \\
        -- bench command ...
    python bench/managed.py --reap          # kill leftovers of managed runs whose owner died

Guarantees, so a finished, failed, interrupted or hung benchmark never leaves a process or the GPU lock behind:
- The GPU lock (/tmp/krata-gpu<N>.lock) is an flock held only by this process. Children do not inherit it, and the
  kernel drops it if this process dies. It is released only after teardown has finished.
- This process becomes a child sub-reaper, so a descendant that daemonizes is re-parented to us, not to init. Teardown
  kills every descendant (found through the parent chain) and every process that carries KRATA_RUN_ID in its
  environment (found even if it left our tree). SIGTERM once, SIGKILL after --grace seconds, repeated scans until
  nothing is left or the deadline passes.
- SIGINT, SIGTERM, SIGHUP and SIGQUIT run the same teardown; further signals during teardown are ignored.
- If this process is SIGKILLed, the server and the benchmark die with it (PR_SET_PDEATHSIG), and the next run, or
  `--reap`, kills anything that survived (marked processes whose owner no longer exists).
- With --timeline FILE, each phase is appended as "<unix time> <name>" (start, lock_acquired, server_launched,
  server_ready, bench_start, bench_end, teardown_start, teardown_done, lock_released), so a run shows where its time goes.
- Exit code: the benchmark's (128 + n when killed by signal n), 124 when --timeout expired, 127 when a command could
  not be started, 3 when something could not be killed, 4 when the server never became ready, 5 when the lock was
  not available. A process stuck in the kernel (state D) cannot be killed: it is reported with code 3 and the lock is
  still released.
"""
import argparse
import contextlib
import ctypes
import fcntl
import functools
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

MARK, OWNER = "KRATA_RUN_ID", "KRATA_RUN_OWNER"
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


class LockTimeout(Exception):
    pass


@contextlib.contextmanager
def gpu_lock(path, wait_s):
    """Exclusive flock on `path`, polling for up to wait_s seconds. Released when the file closes or the process dies."""
    f = open(path, "a+")  # Python opens with O_CLOEXEC: children never inherit it
    deadline = time.time() + wait_s
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() >= deadline:
                f.close()
                raise LockTimeout(f"{path} is held by another process (waited {wait_s} s)") from None
            time.sleep(0.5)
    try:
        yield
    finally:
        f.close()


def _prctl(option, arg):
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(option, arg)


def _die_with_parent(parent):
    _prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:  # the owner died before the prctl took effect
        os._exit(1)


def _stat(pid):
    """(state, ppid, starttime) from /proc/<pid>/stat, or None if the process is gone."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return rest[0], int(rest[1]), int(rest[19])
    except (OSError, IndexError, ValueError):
        return None


def _environ(pid):
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
    except OSError:
        return {}


def _pids():
    return [int(p) for p in os.listdir("/proc") if p.isdigit()]


def find_marked(run_id):
    """Pids (not ours) whose environment carries this run's marker."""
    want = run_id.encode()
    return [p for p in _pids() if p != os.getpid() and _environ(p).get(MARK.encode()) == want]


def descendants(root):
    kids = {}
    for p in _pids():
        s = _stat(p)
        if s:
            kids.setdefault(s[1], []).append(p)
    out, todo = [], [root]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def alive(run_id):
    """Everything this run started that is still running: descendants plus marked processes, zombies excluded."""
    pids = set(descendants(os.getpid())) | set(find_marked(run_id))
    pids.discard(os.getpid())
    for p in list(pids):
        s = _stat(p)
        if s is None or s[0] == "Z":
            pids.discard(p)
            if s:
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(p, os.WNOHANG)  # a re-parented zombie is ours to reap
    return sorted(pids)


def teardown(run_id, grace):
    """SIGTERM what is alive (once per process), then SIGKILL after `grace` seconds. Returns the pids left."""
    sent = set()
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10)):
        deadline = time.time() + wait
        while True:
            pids = alive(run_id)
            if not pids:
                return []
            for p in pids:
                if sig == signal.SIGKILL or p not in sent:
                    with contextlib.suppress(OSError):
                        os.kill(p, sig)
                    sent.add(p)
            if time.time() >= deadline:
                break
            time.sleep(0.2)
    return alive(run_id)


def reap():
    """Kill every marked process whose managed owner no longer exists (the owner was SIGKILLed). Returns the pids."""
    killed = []
    for p in _pids():
        owner = _environ(p).get(OWNER.encode())
        if not owner:
            continue
        pid, _, start = owner.decode().partition(":")
        s = _stat(int(pid)) if pid.isdigit() else None
        if s is None or str(s[2]) != start or s[0] == "Z":  # gone, pid reused, or a zombie
            with contextlib.suppress(OSError):
                os.kill(p, signal.SIGKILL)
            killed.append(p)
    return killed


def _spawn(cmd, env, log_path=None):
    log = open(log_path, "ab") if log_path else None
    try:
        return subprocess.Popen(cmd, env=env, start_new_session=True, stdout=log,
                                stderr=subprocess.STDOUT if log else None,
                                preexec_fn=functools.partial(_die_with_parent, os.getpid()))
    finally:
        if log:
            log.close()  # the child keeps its own copy


def _wait_ready(url, timeout, proc):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def _code(returncode):
    return 128 - returncode if returncode < 0 else returncode  # killed by signal n gives 128 + n


def run(bench, server=None, ready_url=None, ready_timeout=300, lock_path=None, lock_wait=600, timeout=1800,
        grace=30, run_id=None, server_log=None, timeline=None):
    """The whole lifecycle. Returns the exit code described in the module docstring."""
    run_id = run_id or uuid.uuid4().hex[:12]

    def mark(name):
        if timeline:
            with open(timeline, "a") as f:
                f.write(f"{time.time():.3f} {name}\n")

    mark("start")
    me = _stat(os.getpid())
    env = {**os.environ, MARK: run_id, OWNER: f"{os.getpid()}:{me[2]}"}

    stopping = []

    def stop(signum, _frame):
        if not stopping:  # only the first signal unwinds; later ones must not interrupt the teardown
            stopping.append(signum)
            raise SystemExit(128 + signum)  # unwinds through the finally below, which tears everything down

    old = {s: signal.signal(s, stop) for s in SIGNALS}
    _prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
    code, procs = 0, []
    try:
        with (gpu_lock(lock_path, lock_wait) if lock_path else contextlib.nullcontext()):
            mark("lock_acquired")
            try:
                reap()  # leftovers of an earlier run whose owner was killed hard
                ready = True
                if server:
                    procs.append(_spawn(server, env, server_log))
                    mark("server_launched")
                    if ready_url:
                        if _wait_ready(ready_url, ready_timeout, procs[0]):
                            mark("server_ready")
                        else:
                            print(f"managed: server not ready within {ready_timeout} s (or it exited)", file=sys.stderr)
                            code, ready = 4, False
                if ready:
                    mark("bench_start")
                    procs.append(_spawn(bench, env))
                    try:
                        code = _code(procs[-1].wait(timeout=timeout))
                    except subprocess.TimeoutExpired:
                        print(f"managed: benchmark exceeded {timeout} s, killing it", file=sys.stderr)
                        code = 124
                    mark("bench_end")
            except OSError as e:
                print(f"managed: cannot start: {e}", file=sys.stderr)
                code = 127
            finally:
                for s in SIGNALS:
                    signal.signal(s, signal.SIG_IGN)  # a second Ctrl-C must not cut teardown short
                mark("teardown_start")
                left = teardown(run_id, grace)
                for p in procs:
                    p.poll()  # reap our direct children
                mark("teardown_done")
                if left:
                    print(f"managed: could not kill {left}", file=sys.stderr)
                    code = 3
    except LockTimeout as e:
        print(f"managed: {e}", file=sys.stderr)
        code = 5
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    mark("lock_released")
    return code


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--lock-wait", type=float, default=600)
    a.add_argument("--timeout", type=float, default=1800, help="seconds for the benchmark command")
    a.add_argument("--grace", type=float, default=30, help="seconds between SIGTERM and SIGKILL")
    a.add_argument("--server", help="server command line, started first and always stopped at the end")
    a.add_argument("--server-log")
    a.add_argument("--ready-url")
    a.add_argument("--ready-timeout", type=float, default=300)
    a.add_argument("--timeline", help="append the time of each phase to this file")
    a.add_argument("--reap", action="store_true")
    a.add_argument("bench", nargs=argparse.REMAINDER)
    n = a.parse_args(argv)
    if n.reap:
        print("reaped", reap())
        return 0
    bench = n.bench[1:] if n.bench[:1] == ["--"] else n.bench
    if not bench:
        a.error("no benchmark command (put it after --)")
    return run(bench, shlex.split(n.server) if n.server else None, n.ready_url, n.ready_timeout,
               f"/tmp/krata-gpu{n.gpu}.lock", n.lock_wait, n.timeout, n.grace, server_log=n.server_log,
               timeline=n.timeline)


if __name__ == "__main__":
    sys.exit(main())
