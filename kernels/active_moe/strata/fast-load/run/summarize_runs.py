"""Summarize managed start runs: start seconds, greedy md5, decode tok/s, disk MB read, load before. usage: summarize_runs.py DIR..."""
import hashlib
import os
import re
import sys

rows = []
for d in sys.argv[1:]:
    def rd(name, d=d):
        p = os.path.join(d, name)
        return open(p).read() if os.path.exists(p) else ""
    tl = {}
    for line in rd("timeline.txt").splitlines():
        parts = line.split()
        if len(parts) == 2:
            tl[parts[1]] = float(parts[0])
    start = tl["server_ready"] - tl["server_launched"] if "server_ready" in tl and "server_launched" in tl else float("nan")
    greedy = rd("greedy.txt")
    md5 = hashlib.md5(greedy.encode()).hexdigest()[:12] if greedy else "-"
    m = re.search(r"decode_tok_s ([\d.]+)", rd("decode.txt"))
    dec = float(m.group(1)) if m else float("nan")
    bi = 0.0
    lines = rd("vmstat.txt").splitlines()[2:]
    for line in lines:
        f = line.split()
        if len(f) > 9 and f[8].isdigit():
            bi += int(f[8])
    load = re.search(r"load average: ([\d.]+)", rd("load-before.txt"))
    fill = re.search(r"fill \(first touch and copy\) ([\d.]+)", rd("engine.log"))
    variant = os.path.basename(d).split("-")[1] if "-" in os.path.basename(d) else d
    cache = os.path.basename(d).split("-")[1]
    rows.append((os.path.basename(d), start, md5, dec, bi / 1024, float(load.group(1)) if load else float("nan"),
                 fill.group(1) if fill else "-", open(os.path.join(d, "exit.txt")).read().strip() if os.path.exists(os.path.join(d, "exit.txt")) else "-"))
print(f"{'run':28} {'start_s':>8} {'greedy_md5':>13} {'decode':>8} {'disk_MB':>9} {'load1':>6} {'fill_s':>7}  exit")
for r in rows:
    print(f"{r[0]:28} {r[1]:8.2f} {r[2]:>13} {r[3]:8.2f} {r[4]:9.0f} {r[5]:6.2f} {r[6]:>7}  {r[7]}")
