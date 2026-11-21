"""One engine, one setting: decode, prefill at two sizes, and the largest prompt that takes the layer-major path.

usage: sweep.py URL ENGINE_LOG OUT.json [--lo REPEATS] [--hi REPEATS] [--fixed-only] [--hold MIB]

URL is a running server (managed.py starts it). A prompt is the benchmark's paragraph repeated R times (about 53 tokens each,
unique first line, so no prefix reuse). After every request the new lines of ENGINE_LOG say which path ran:
"layer-major prompt: N tokens" (layer-major) or "layer-major buffers ... do not fit (M MiB free)" (chunked fallback).
The search finds the largest R (between --lo and --hi, default 1 and 75) on the layer-major path by bisection (assumes
that a smaller prompt fits when a larger one does). OUT.json has the decode speed, the two fixed prefill runs and the probes.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "bench"))
import bench_server as b  # noqa: E402

url, log, out = sys.argv[1:4]
lo = int(sys.argv[sys.argv.index("--lo") + 1]) if "--lo" in sys.argv else 1
hi = int(sys.argv[sys.argv.index("--hi") + 1]) if "--hi" in sys.argv else 75
model = b.model_id(url)
pos = [os.path.getsize(log) if os.path.exists(log) else 0]


def new_log():
    with open(log, errors="replace") as f:
        f.seek(pos[0])
        s = f.read()
        pos[0] = f.tell()
    return s


def probe(reps):
    new_log()
    ttft, _, ptok, _ = b.prefill(url, model, reps)
    s = new_log()
    m = re.search(r"layer-major prompt: (\d+) tokens", s)
    nf = re.search(r"do not fit \((\d+) MiB free\)", s)
    r = {"repeats": reps, "prompt_tokens": ptok, "tok_s": round(ptok / ttft, 1), "ttft_s": round(ttft, 2),
         "layer_major": bool(m), "free_mib_at_fallback": int(nf.group(1)) if nf else None}
    print(json.dumps(r), flush=True)
    return r


if "--hold" in sys.argv:   # take device memory away (the torch context, about 0.3 GiB, comes on top) to find the cliff
    import subprocess as sp
    import time
    mib = int(sys.argv[sys.argv.index("--hold") + 1])
    code = f"import torch,time;x=torch.empty({mib}<<20,dtype=torch.uint8,device='cuda');print('held',flush=True);time.sleep(3600)"
    held = sp.Popen([os.environ["HOLD_PY"], "-c", code], stdout=sp.PIPE, text=True,
                    env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0"))
    assert held.stdout.readline().strip() == "held"
    time.sleep(2)
res = {"decode": None, "fixed": [], "probes": []}
import subprocess  # noqa: E402
try:   # device memory of the idle engine (GPU 0): the whole-card view, the layer-major buffers come out of this
    q = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30).stdout.split(",")
    res["gpu_used_mib"], res["gpu_total_mib"] = int(q[0]), int(q[1])   # after --hold: the card as the prompt sees it
except Exception:  # noqa: BLE001
    pass
new_log()
# the same prompt twice: the slots adapt to what a request used, and the paired runs measure after a greedy request too
res["decode_cold"] = round(b.run(url, model, b.DECODE_PROMPT, b.DECODE_TOKENS)[1], 2)
res["decode"] = round(b.run(url, model, b.DECODE_PROMPT, b.DECODE_TOKENS)[1], 2)
print("decode cold", res["decode_cold"], "decode", res["decode"], flush=True)
for reps in (23, 54):
    res["fixed"].append(probe(reps))
best, first = None, True
if "--fixed-only" in sys.argv:
    lo, hi = 1, 0
while lo <= hi:
    mid = hi if first else (lo + hi + 1) // 2   # the largest size first: often the answer
    first = False
    r = probe(mid)
    res["probes"].append(r)
    if r["layer_major"]:
        best, lo = r, mid + 1
    else:
        hi = mid - 1
res["largest"] = best
json.dump(res, open(out, "w"), indent=1)
