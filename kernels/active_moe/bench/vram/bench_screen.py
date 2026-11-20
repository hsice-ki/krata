"""Screening decode benchmark (owner protocol, 2026-11-20): one warm-up run, then 3 decode runs; no prefill.
Usage: bench_screen.py URL LABEL. Imports the prompt and the run helper from kernels/active_moe/bench/bench_server.py."""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bench_server as b  # noqa: E402

url, label = sys.argv[1], sys.argv[2]
model = b.model_id(url)
runs = [b.run(url, model, b.DECODE_PROMPT, b.DECODE_TOKENS) for _ in range(4)]  # runs[0] is the warm-up
dec = [r[1] for r in runs[1:]]
print(json.dumps({"engine": label, "screening": True, "warmup": 1, "runs": len(dec),
                  "decode_tok_s": round(statistics.median(dec), 2), "decode_tok_s_min": round(min(dec), 2),
                  "decode_tok_s_max": round(max(dec), 2), "decode_runs_tok_s": [round(x, 2) for x in dec]}))
