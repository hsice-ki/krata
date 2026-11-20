"""Linux-only checks for bench/hostgate.py: our own processes are not counted, a foreign busy process is reported,
and the GPU check reads nvidia-smi (a fake one here, so no GPU is needed)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

BENCH = Path(__file__).parent / "bench"
sys.path.insert(0, str(BENCH))
managed = pytest.importorskip("managed", reason="needs fcntl and /proc (Linux)")
hostgate = pytest.importorskip("hostgate", reason="needs fcntl and /proc (Linux)")

PY = sys.executable
SPIN = "while True: pass"


def busy_pids(items):
    return [d["pid"] for d in items]


def test_result_has_the_gate_keys_and_validity_follows_reasons():
    r = hostgate.check(gpu=False, sample_s=0.5)
    assert isinstance(r["valid"], bool) and isinstance(r["reasons"], list)
    assert r["valid"] == (not r["reasons"])
    for key in ("foreign_total_cores", "foreign_busy", "ours_busy", "uptime", "loadavg", "node0_free_mb",
                "gpu_clocks", "gpu_apps"):
        assert key in r
    assert r["gpu_apps"] is None and r["gpu_clocks"] is None  # gpu=False reads no GPU state


def test_our_own_child_is_not_foreign():
    child = subprocess.Popen([PY, "-c", SPIN])  # a descendant of this process
    try:
        r = hostgate.check(gpu=False, sample_s=1.0)
        assert child.pid in busy_pids(r["ours_busy"])
        assert child.pid not in busy_pids(r["foreign_busy"])
    finally:
        child.kill()
        child.wait()


def test_marked_managed_process_is_not_foreign(tmp_path):
    # The server is a spinner started by managed.run (it carries KRATA_RUN_ID, and it is not a descendant of the
    # gate process that runs as the benchmark). The gate must still count it as ours.
    pidfile, result = tmp_path / "pid", tmp_path / "gate.json"
    server = [PY, "-c", f"import os\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\n{SPIN}"]
    gate = ("import json, sys; sys.path.insert(0, %r); import hostgate; "
            "open(sys.argv[1], 'w').write(json.dumps(hostgate.check(gpu=False, sample_s=1.0)))") % str(BENCH)
    code = managed.run([PY, "-c", gate, str(result)], server=server, grace=2, run_id="t-gate-marked")
    r = json.loads(result.read_text())
    spinner = int(pidfile.read_text())
    assert code == 0
    assert spinner in busy_pids(r["ours_busy"])
    assert spinner not in busy_pids(r["foreign_busy"])


def test_foreign_busy_process_is_reported_and_its_total_counts():
    managed._prctl(36, 0)  # a subreaper would adopt the orphan below and make it our descendant
    sh = subprocess.run(["sh", "-c", f"{PY} -c '{SPIN}' </dev/null >/dev/null 2>&1 & echo $!"],
                        capture_output=True, text=True, check=True)
    pid = int(sh.stdout.strip())  # sh has exited, so the spinner belongs to init, not to this process
    try:
        r = hostgate.check(gpu=False, sample_s=1.5)
        foreign = [d for d in r["foreign_busy"] if d["pid"] == pid]
        assert foreign and foreign[0]["cores"] > hostgate.BUSY_CORES
        assert r["foreign_total_cores"] >= foreign[0]["cores"]
    finally:
        os.kill(pid, 9)
        end = time.time() + 5
        while managed._stat(pid) is not None and managed._stat(pid)[0] != "Z" and time.time() < end:
            time.sleep(0.05)


def _fake_nvidia_smi(bin_dir, ours_pid):
    """A nvidia-smi stand-in: one of our processes, the desktop's Xorg and ptyxis, and one foreign training job."""
    script = bin_dir / "nvidia-smi"
    script.write_text(
        "#!/bin/sh\n"
        "case \"$*\" in\n"
        f"  *compute-apps*) printf '%s\\n' '{ours_pid}, /usr/bin/python3, 3000' '4242, /usr/lib/xorg/Xorg, 40' "
        "'4343, /usr/bin/ptyxis, 43' '77777, /opt/train/trainer, 9000' ;;\n"
        "  *) echo '1000, 1200' ;;\n"
        "esac\n")
    script.chmod(0o755)
    return script


def test_gpu_check_sorts_our_desktop_and_foreign_compute_apps(tmp_path, monkeypatch):
    child = subprocess.Popen([PY, "-c", SPIN])
    try:
        _fake_nvidia_smi(tmp_path, child.pid)
        monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
        apps = hostgate.gpu_check(hostgate.our_pids())
        assert [a["pid"] for a in apps["ours"]] == [str(child.pid)]
        assert {a["name"] for a in apps["desktop"]} == {"/usr/lib/xorg/Xorg", "/usr/bin/ptyxis"}
        assert [a["pid"] for a in apps["foreign"]] == ["77777"]
        r = hostgate.check(gpu=True, sample_s=0.5)
        assert r["valid"] is False
        assert any("77777" in reason for reason in r["reasons"])
        assert r["gpu_clocks"] == {"sm_mhz": 1000, "mem_mhz": 1200}
    finally:
        child.kill()
        child.wait()


def test_missing_nvidia_smi_makes_the_host_invalid(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # no nvidia-smi, no uptime, no numactl
    r = hostgate.check(gpu=True, sample_s=0.2)
    assert r["valid"] is False
    assert any("GPU compute apps unknown" in reason for reason in r["reasons"])
    assert r["node0_free_mb"] is None and r["uptime"] == ""
