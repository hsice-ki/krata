"""Per-thread CPU of the engine process during a start: one line per 0.5 s. usage: cpu_sampler.py OUT [SECONDS]
Columns: unix time, busy cores (all threads), threads above 0.5 core, busiest thread (tid, cores)."""
import os
import sys
import time

out = sys.argv[1]
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
HZ = os.sysconf("SC_CLK_TCK")


def engine_pid():
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"strata-base") or a.endswith(b"strata-fast") or a.endswith(b"strata-timed") or a.endswith(b"strata-n0")
               for a in cmd[:1]) and b"--native" in cmd:
            return int(p)
    return None


def ticks(pid):
    res = {}
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                f = open(f"/proc/{pid}/task/{t}/stat").read()
                parts = f[f.rindex(")") + 2:].split()
                res[t] = int(parts[11]) + int(parts[12])
            except OSError:
                pass
    except OSError:
        pass
    return res


t_end = time.time() + limit
pid, prev, last_t = None, {}, time.time()
with open(out, "w") as f:
    f.write("time busy_cores threads_over_half_core busiest_tid busiest_cores\n")
    while time.time() < t_end:
        time.sleep(0.5)
        if pid is None:
            pid = engine_pid()
            if pid is None:
                continue
            prev = ticks(pid)
            last_t = time.time()
            continue
        now = time.time()
        cur = ticks(pid)
        if not cur:
            break
        dt = now - last_t
        per = {t: (cur[t] - prev.get(t, cur[t])) / HZ / dt for t in cur}
        busy = sum(per.values())
        over = sum(1 for v in per.values() if v > 0.5)
        bt = max(per, key=per.get) if per else "-"
        f.write(f"{now:.1f} {busy:.2f} {over} {bt} {per.get(bt, 0):.2f}\n")
        f.flush()
        prev, last_t = cur, now
