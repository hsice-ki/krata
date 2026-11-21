"""paired.py --bench-script for the slot sweep: bench_server.py with the same arguments, then the engine's own counters.

    slot_point.py URL NAME [bench_server flags] --out FILE            (paired.py calls it so)
    slot_point.py URL NAME --prompt-only --out FILE                   (one request, max_tokens 1: the prompt's share)

Adds to the JSON in FILE: vram_free_mib (nvidia-smi, GPU 0, before the requests), and, from the engine's report line
"hybrid experts: G of N batch entries on the GPU (P%), C on the CPU pool in T ms, R slot replacements" (printed only
when the engine exits through the front end's STOP and QUIT, so this script stops the front end with SIGINT and
waits for the line): gpu_entries, cpu_entries, hit_pct, slot_replacements. The counters are cumulative from the end
of the engine's warm-up, so they cover the 56-token prompt and the 256 decoded tokens of the decode test.
Not used for a prefill run (its counters would mix in the 2,000-token prompt).
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "bench_server.py"
LINE = re.compile(r"hybrid experts: (\d+) of (\d+) batch entries on the GPU \(([\d.]+)%\), (\d+) on the CPU pool in (\d+) ms, (\d+) slot replacements")


def free_mib():
    r = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def front_end(port):
    """(pid, engine log path) of the front end serving on `port`."""
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"serve/server.py" in args and b"--port" in args and args[args.index(b"--port") + 1].decode() == str(port):
            cfg = json.load(open(args[args.index(b"--config") + 1].decode()))
            return int(p.name), cfg["log"]
    raise RuntimeError("front end not found")


def counters(port, wait_s=90):
    pid, log = front_end(port)
    os.kill(pid, signal.SIGINT)
    end = time.time() + wait_s
    while time.time() < end:
        found = LINE.findall(open(log, errors="replace").read())
        if found:
            g, n, pct, c, ms, r = found[-1]
            return {"gpu_entries": int(g), "cpu_entries": int(c), "hit_pct": float(pct), "slot_replacements": int(r)}
        time.sleep(1)
    return {"counters_error": "no report line within %d s" % wait_s}


def main(argv):
    url, out = argv[0], argv[argv.index("--out") + 1]
    port = int(url.rsplit(":", 1)[1])
    free = free_mib()
    if "--prompt-only" in argv:
        sys.path.insert(0, str(BENCH.parent))
        import bench_server as b
        b.run(url, b.model_id(url), b.DECODE_PROMPT, 1)
        res = {}
    else:
        rc = subprocess.run([sys.executable, str(BENCH), *argv]).returncode
        if rc != 0 or not os.path.exists(out):
            return rc or 1
        res = json.load(open(out))
    res["vram_free_mib"] = free
    if "--prefill-only" not in argv:
        res.update(counters(port))
    json.dump(res, open(out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
