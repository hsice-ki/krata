"""Idle-host gate for a benchmark (Linux): the host must be quiet apart from our own processes.

    python bench/hostgate.py [--no-gpu] [--sample 2]     # prints the JSON; exit 0 when valid, 1 when not

Library: check(gpu=True, sample_s=SAMPLE_S) returns a dict with "valid" (bool), "reasons" (why it is not valid,
empty when valid) and the readings. The old load-average gate is not used for validity: our own engine spins its
pool threads, so the load average is high on a quiet host. The load is still recorded.

Our processes: the descendants of the calling process, plus every process whose environment carries KRATA_RUN_ID
(managed.py marks everything it starts, see managed.alive). Everything else is foreign.
- CPU: each foreign process's CPU time is read from /proc/<pid>/stat over `sample_s` seconds. A process above
  BUSY_CORES (5% of one core) is listed; the total of all foreign processes must stay below FOREIGN_LIMIT_CORES
  (150% of one core). Our busy processes are listed as "ours_busy" for information only.
- GPU: `nvidia-smi --query-compute-apps`. A compute app whose pid is ours is fine. A compute app whose process name
  contains one of DESKTOP_GPU (the desktop's own GPU clients: Xorg, gnome-shell, ptyxis, Docker Desktop) is ignored
  and listed as "desktop". Any other compute app is foreign and makes the host invalid. If nvidia-smi is missing or
  fails, the GPU state is unknown and the host is invalid (unless gpu=False).
Readings (not gates): uptime and load averages, free memory of NUMA node 0 (`numactl -H`), GPU clocks (SM and memory).
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # managed.py lives next to this file
import managed  # noqa: E402  (needs fcntl and /proc: Linux)

FOREIGN_LIMIT_CORES = 1.5  # total CPU of all foreign processes; 150% of one core
BUSY_CORES = 0.05  # a foreign process above 5% of one core is listed
SAMPLE_S = 2.0
DESKTOP_GPU = ("xorg", "gnome-shell", "ptyxis", "docker desktop")  # matched as lower-case substrings of the process name
CLK_TCK = os.sysconf("SC_CLK_TCK")


def _cmd(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:120]
    except OSError:
        return ""


def _ticks(pid):
    """utime + stime of a process in clock ticks, or None when it cannot be read."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return int(rest[11]) + int(rest[12])  # fields 14 and 15
    except (OSError, IndexError, ValueError):
        return None


def our_pids():
    """Descendants of this process, plus everything carrying the managed-run marker, plus this process."""
    ours = set(managed.descendants(os.getpid())) | {os.getpid()}
    for p in managed._pids():
        if managed.MARK.encode() in managed._environ(p):
            ours.add(p)
    return ours


def cpu_check(ours, sample_s):
    before = {p: t for p in managed._pids() if (t := _ticks(p)) is not None}
    t0 = time.time()
    time.sleep(sample_s)
    dt = time.time() - t0
    foreign, busy_ours, total = [], [], 0.0
    for p in managed._pids():
        now = _ticks(p)
        if now is None:
            continue
        cores = max(0, now - before.get(p, 0)) / CLK_TCK / dt
        if p in ours:
            if cores > BUSY_CORES:
                busy_ours.append({"pid": p, "cores": round(cores, 3), "cmd": _cmd(p)})
            continue
        total += cores
        if cores > BUSY_CORES:
            foreign.append({"pid": p, "cores": round(cores, 3), "cmd": _cmd(p)})
    return {"foreign_total_cores": round(total, 3), "foreign_busy": sorted(foreign, key=lambda d: -d["cores"]),
            "ours_busy": sorted(busy_ours, key=lambda d: -d["cores"]), "sample_s": round(dt, 2)}


def gpu_check(ours):
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    out = {"ours": [], "desktop": [], "foreign": []}
    for row in csv.reader(io.StringIO(r.stdout), skipinitialspace=True):
        if len(row) < 2:
            continue
        pid, name = row[0].strip(), row[1].strip()
        mem = row[2].strip() if len(row) > 2 else ""
        item = {"pid": pid, "name": name, "mib": mem}
        if pid.isdigit() and int(pid) in ours:
            out["ours"].append(item)
        elif any(s in name.lower() for s in DESKTOP_GPU):
            out["desktop"].append(item)
        else:
            out["foreign"].append(item)
    return out


def _uptime():
    try:
        return subprocess.run(["uptime"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _node0_free_mb():
    try:
        out = subprocess.run(["numactl", "-H"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"node 0 free:\s*(\d+)\s*MB", out)
    return int(m.group(1)) if m else None


def _gpu_clocks():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem", "--format=csv,noheader,nounits",
                              "-i", "0"], capture_output=True, text=True, timeout=10).stdout
        sm, mem = (int(x) for x in out.strip().split(",")[:2])
        return {"sm_mhz": sm, "mem_mhz": mem}
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def check(gpu=True, sample_s=SAMPLE_S):
    ours = our_pids()
    cpu = cpu_check(ours, sample_s)
    gpu_apps = gpu_check(ours) if gpu else None
    reasons = []
    if cpu["foreign_total_cores"] > FOREIGN_LIMIT_CORES:
        reasons.append(f"foreign CPU {cpu['foreign_total_cores']:.2f} cores, above {FOREIGN_LIMIT_CORES}")
    if gpu:
        if gpu_apps is None:
            reasons.append("GPU compute apps unknown (nvidia-smi missing or failed)")
        elif gpu_apps["foreign"]:
            names = ", ".join(f"{a['pid']} {a['name']}" for a in gpu_apps["foreign"])
            reasons.append(f"foreign GPU compute process: {names}")
    return {"valid": not reasons, "reasons": reasons, **cpu,
            "gpu_apps": gpu_apps, "uptime": _uptime(), "loadavg": [round(x, 2) for x in os.getloadavg()],
            "node0_free_mb": _node0_free_mb(), "gpu_clocks": _gpu_clocks() if gpu else None}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-gpu", action="store_true", help="skip the nvidia-smi checks")
    a.add_argument("--sample", type=float, default=SAMPLE_S, help="seconds of CPU sampling (default 2)")
    n = a.parse_args(argv)
    res = check(gpu=not n.no_gpu, sample_s=n.sample)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
