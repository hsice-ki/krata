"""Where the time of one managed benchmark run goes: python summarize.py <run dir> (full/ or fast/ next to this file).

Reads timeline.txt (managed.py phases), requests.txt (one line per request: start end seconds name json),
phases.txt (greedy and timed_bench spans) and engine.ts (the engine log with a unix time on each line).
"""
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
tl = {}
for line in (d / "timeline.txt").read_text().splitlines():
    t, name = line.split()
    tl[name] = float(t)
total = tl["lock_released"] - tl["start"]

eng = [(float(t), rest) for t, rest in (line.split(" ", 1) for line in (d / "engine.ts").read_text().splitlines())]


def at(pattern):
    return next(t for t, text in eng if re.search(pattern, text))


launched = tl["server_launched"]
started, weights = at(r"engine started"), at(r"753 tensors")
placed, warmed = at(r"hybrid experts: .* in pinned host memory"), tl["server_ready"]
warm = float(re.search(r"warmed up in ([\d.]+) s", next(x for _, x in eng if "warmed up" in x)).group(1))

req = [line.split(None, 4) for line in (d / "requests.txt").read_text().splitlines()]
secs = lambda prefix: [float(r[2]) for r in req if r[3].startswith(prefix)]  # noqa: E731
greedy = [float(b) - float(a) for a, b, n in (line.split() for line in (d / "phases.txt").read_text().splitlines())
          if n.startswith("greedy")]

rows = [
    ("waiting for the GPU lock", tl["lock_acquired"] - tl["start"]),
    ("engine: front end and process start", started - launched),
    ("engine: load the GPU weights (4.4 GiB)", weights - started),
    ("engine: place the experts in pinned host memory (18.75 GiB)", placed - weights),
    ("engine: warm-up", warm),
    ("engine: rest of start-up (readiness poll, model list)", warmed - placed - warm),
    ("greedy runs (%d)" % len(greedy), sum(greedy)),
    ("decode requests (%d, 256 tokens)" % len(secs("decode")), sum(secs("decode"))),
    ("prefill requests (%d, about 2,400 tokens)" % len(secs("prefill")), sum(secs("prefill"))),
    ("teardown (SIGTERM, wait, verify nothing is left)", tl["teardown_done"] - tl["teardown_start"]),
]
rest = total - sum(v for _, v in rows)
rows.append(("probes and bookkeeping", rest))
print(f"{'phase':62s} {'seconds':>8s} {'share':>6s}")
for name, v in rows:
    print(f"{name:62s} {v:8.1f} {v / total:6.1%}")
print(f"{'total (lock_acquired to lock_released, plus lock wait)':62s} {total:8.1f}")
for kind in ("decode", "prefill"):
    timed = [x for r, x in zip(req, [float(r[2]) for r in req]) if r[3].startswith(kind) and "warmup" not in r[3]]
    if timed:
        print(f"{kind}: {len(timed)} timed request(s), {min(timed):.3f} to {max(timed):.3f} s each, "
              f"spread {(max(timed) - min(timed)) / min(timed):.2%}")
print("result:", json.dumps(json.loads((d / "result.json").read_text())))
