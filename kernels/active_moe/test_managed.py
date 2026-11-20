"""Linux-only checks for bench/managed.py: nothing a managed run starts survives it, and the lock is always released."""
import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "bench"))
managed = pytest.importorskip("managed", reason="needs fcntl and /proc (Linux)")

PY = sys.executable
SLEEP = "import time; time.sleep(300)"
# Starts a grandchild in its own session (a process-group kill would miss it), optionally with an empty
# environment (the marker is gone), and writes its pid to argv[1].
SPAWNER = (
    "import subprocess,sys,time\n"
    "cmd = [sys.executable, '-c', 'import time; time.sleep(300)']\n"
    "if sys.argv[2] == 'scrub': cmd = ['env', '-i'] + cmd\n"
    "p = subprocess.Popen(cmd, start_new_session=True)\n"
    "open(sys.argv[1], 'w').write(str(p.pid))\n"
    "time.sleep(300)\n")
WAIT_FOR_FILE = "import os,sys,time\nwhile not os.path.exists(sys.argv[1]): time.sleep(0.1)\ntime.sleep(0.3)\n"


def gone(pid):
    s = managed._stat(pid)
    return s is None or s[0] == "Z"


def wait_for(path, seconds=15):
    end = time.time() + seconds
    while not os.path.exists(path) or not Path(path).read_text():
        assert time.time() < end, f"{path} never appeared"
        time.sleep(0.1)
    return int(Path(path).read_text())


@pytest.mark.parametrize("mode", ["escape", "scrub"])
def test_grandchildren_that_left_the_process_group_or_the_environment_are_killed(tmp_path, mode):
    pidfile = str(tmp_path / "pid")
    code = managed.run([PY, "-c", WAIT_FOR_FILE, pidfile], server=[PY, "-c", SPAWNER, pidfile, mode], grace=2,
                       run_id=f"t-{mode}")
    pid = int(Path(pidfile).read_text())  # the grandchild really existed
    assert code == 0 and gone(pid) and managed.find_marked(f"t-{mode}") == []


def test_hung_benchmark_is_killed_at_the_timeout():
    t0 = time.time()
    code = managed.run([PY, "-c", SLEEP], timeout=1, grace=2, run_id="t-hung")
    assert code == 124 and time.time() - t0 < 15 and managed.find_marked("t-hung") == []


def test_process_that_ignores_sigterm_gets_sigkill():
    ignore = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"
    t0 = time.time()
    code = managed.run([PY, "-c", ignore], timeout=1, grace=1, run_id="t-ignore")
    assert code == 124 and time.time() - t0 < 15 and managed.find_marked("t-ignore") == []


def test_exit_codes_for_signal_death_and_missing_command():
    assert managed.run([PY, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGKILL)"], run_id="t-kill") == 137
    assert managed.run(["/no/such/command"], run_id="t-missing") == 127


def test_failed_server_start_is_reported_and_cleaned_up():
    code = managed.run([PY, "-c", "print(1)"], server=[PY, "-c", SLEEP], ready_url="http://127.0.0.1:9/never",
                       ready_timeout=1, grace=2, run_id="t-notready")
    assert code == 4 and managed.find_marked("t-notready") == []


def test_lock_is_exclusive_held_during_the_run_and_free_afterwards(tmp_path):
    lock = str(tmp_path / "gpu.lock")
    with managed.gpu_lock(lock, 1):
        with pytest.raises(managed.LockTimeout):
            with managed.gpu_lock(lock, 0.5):
                pass
        assert managed.run([PY, "-c", "pass"], lock_path=lock, lock_wait=0.5, run_id="t-busy") == 5
    probe = ("import sys; sys.path.insert(0, %r); import managed\n"
             "try:\n    managed.gpu_lock(%r, 0).__enter__()\nexcept managed.LockTimeout:\n    sys.exit(0)\nsys.exit(1)"
             % (str(Path(__file__).parent / "bench"), lock))
    assert managed.run([PY, "-c", probe], lock_path=lock, lock_wait=1, run_id="t-held") == 0  # held while it ran
    with managed.gpu_lock(lock, 1):  # and free again
        pass


def start_wrapper(tmp_path):
    pidfile = str(tmp_path / "pid")
    p = subprocess.Popen([PY, str(Path(__file__).parent / "bench" / "managed.py"), "--grace", "2", "--server",
                          f"{PY} -c '{SLEEP}'", "--", PY, "-c", SPAWNER, pidfile, "escape"], start_new_session=True)
    return p, wait_for(pidfile)


def test_signals_to_the_wrapper_tear_everything_down_even_twice(tmp_path):
    p, grandchild = start_wrapper(tmp_path)
    try:
        owner = f"{managed.OWNER}"
        mine = [q for q in managed._pids() if managed._environ(q).get(owner.encode(), b"").startswith(str(p.pid).encode())]
        assert len(mine) >= 2  # server and benchmark
        os.kill(p.pid, signal.SIGTERM)
        os.kill(p.pid, signal.SIGINT)  # a second signal during teardown must not cut it short
        assert p.wait(timeout=30) in (143, 130)
        assert gone(grandchild) and all(gone(q) for q in mine)
    finally:
        with contextlib.suppress(OSError):
            os.killpg(p.pid, signal.SIGKILL)


def test_hard_kill_of_the_wrapper_leaves_nothing_after_reap(tmp_path):
    p, grandchild = start_wrapper(tmp_path)
    try:
        os.kill(p.pid, signal.SIGKILL)  # no teardown runs; PDEATHSIG covers the direct children only
        p.wait(timeout=10)
        time.sleep(1)
        managed.reap()
        deadline = time.time() + 5
        while not gone(grandchild) and time.time() < deadline:
            time.sleep(0.2)
        assert gone(grandchild)
    finally:
        with contextlib.suppress(OSError):
            os.kill(grandchild, signal.SIGKILL)


def test_reap_ignores_live_owners_and_kills_orphans_and_reused_pids():
    me = managed._stat(os.getpid())[2]
    live = {**os.environ, managed.MARK: "t-live", managed.OWNER: f"{os.getpid()}:{me}"}
    reused = {**os.environ, managed.MARK: "t-reused", managed.OWNER: f"{os.getpid()}:1"}  # same pid, other start time
    a = subprocess.Popen(["sleep", "300"], env=live, start_new_session=True)
    b = subprocess.Popen(["sleep", "300"], env=reused, start_new_session=True)
    try:
        killed = managed.reap()
        assert b.pid in killed and a.pid not in killed
        b.wait(timeout=5)
        assert b.returncode == -signal.SIGKILL and a.poll() is None
    finally:
        a.kill()
        b.kill()



def test_timeline_records_the_phases_in_order(tmp_path):
    tl = tmp_path / "timeline"
    assert managed.run([PY, "-c", "pass"], server=[PY, "-c", SLEEP], lock_path=str(tmp_path / "l"), grace=2,
                       run_id="t-timeline", timeline=str(tl)) == 0
    rows = [line.split() for line in tl.read_text().splitlines()]
    names = [r[1] for r in rows]
    assert names == ["start", "lock_acquired", "server_launched", "bench_start", "bench_end", "teardown_start",
                     "teardown_done", "lock_released"]
    assert [float(r[0]) for r in rows] == sorted(float(r[0]) for r in rows)
