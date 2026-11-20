"""Benchmark protocol with a timestamp on every request. usage: [RUNS=7] [WARMUP=1] timed_bench.py <url> <timeline file>"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # bench/bench_server.py
import bench_server as b  # noqa: E402

url, path = sys.argv[1], sys.argv[2]
log = open(path, "a")


def timed(name, fn):
    t0 = time.time()
    r = fn()
    t1 = time.time()
    log.write(f"{t0:.3f} {t1:.3f} {t1 - t0:8.3f} {name} {json.dumps(r)}\n")
    log.flush()
    return r


N = int(os.environ.get("RUNS", "7"))
WARM = os.environ.get("WARMUP", "1") == "1"
m = timed("model_id", lambda: b.model_id(url))
if WARM:
    timed("decode_warmup", lambda: b.run(url, m, b.DECODE_PROMPT, b.DECODE_TOKENS))
dec = [timed(f"decode_run_{i + 1}", lambda: b.run(url, m, b.DECODE_PROMPT, b.DECODE_TOKENS)) for i in range(N)]
if WARM:
    timed("prefill_warmup", lambda: b.prefill(url, m))
pre = [timed(f"prefill_run_{i + 1}", lambda: b.prefill(url, m)) for i in range(N)]
print(json.dumps({"decode_tok_s": sorted(r[1] for r in dec)[len(dec) // 2], "prefill_tok_s": sorted(r[2] / r[0] for r in pre)[len(pre) // 2],
                  "prompt_tokens": pre[0][2]}))
