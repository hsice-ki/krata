"""MTP decode benchmark for one running Strata server.

For each prompt: one warm-up, then 7 greedy runs of 256 tokens (same settings as bench_server.py).
Reads the server's /metrics before and after each prompt and reports the draft acceptance
(drafts accepted / drafts offered) over that prompt's runs, when the server reports those counters.
Usage: python3 mtp_bench.py URL LABEL [PROMPT ...]
"""
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import bench_server as b  # noqa: E402
from prompts import PROMPTS  # noqa: E402

RUNS = 7


def metrics(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
            text = r.read().decode()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-0-9.eE+]+)$", line)
        if m and ("draft" in m.group(1) or "accept" in m.group(1) or "spec" in m.group(1)):
            out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    if not out:
        out["raw"] = text[:2000]
    return out


def main():
    url, label = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(PROMPTS)
    model = b.model_id(url)
    result = {"engine": label, "model": model, "runs": RUNS, "prompts": {}}
    for name in names:
        prompt = PROMPTS[name]
        b.run(url, model, prompt, b.DECODE_TOKENS)  # warm-up
        m0 = metrics(url)
        runs = [b.run(url, model, prompt, b.DECODE_TOKENS) for _ in range(RUNS)]
        m1 = metrics(url)
        s = b.spread([r[1] for r in runs])
        rec = {"decode_tok_s": round(s["median"], 2), "min": round(s["min"], 2), "max": round(s["max"], 2),
               "runs_tok_s": [round(r[1], 2) for r in runs], "completion_tokens": [r[3] for r in runs],
               "metrics_before": m0, "metrics_after": m1}
        offered = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1 if isinstance(m1.get(k), float)}
        rec["metric_delta"] = offered
        result["prompts"][name] = rec
        print(json.dumps({"prompt": name, "decode_tok_s": rec["decode_tok_s"], "min": rec["min"], "max": rec["max"]}),
              file=sys.stderr, flush=True)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
