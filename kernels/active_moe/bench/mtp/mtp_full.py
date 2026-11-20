"""Follow-up MTP measurements for one running Strata server (issue #60, part 2).

Per session (one server, one setting):
  greedy   the four prompts, 256 tokens, non-streaming, text saved for byte comparison
  decode   prompts named in --decode, 7 timed runs of 256 tokens after a warm-up
  prefill  a prompt of about 2,397 tokens (calibrated once per session), 7 timed runs, 1 output token
  long     the benchmark prompt, 1,024 tokens, 7 timed runs after a warm-up (with --long)
Acceptance comes from the engine log (script prints nothing about it: read drafts.txt afterwards).
Usage: python3 mtp_full.py URL LABEL OUTDIR [--decode bench,code] [--prefill] [--long]
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import bench_server as b  # noqa: E402
from prompts import PROMPTS  # noqa: E402

RUNS = 7
PREFILL_TARGET = 2397
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega river stone lamp window garden engine signal harbor ledger orchard").split()


def chat(url, model, prompt, max_tokens):
    body = json.dumps({"model": model, "stream": False, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}],
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"], out["usage"]["completion_tokens"]


def prefill_prompt(words, uid):
    body = " ".join(WORDS[(i * 7) % len(WORDS)] for i in range(words))
    return f"Run id {uid}.\n\n{body}\nSummarize the text above in one sentence."


def calibrate(url, model):
    """Words per prompt so that the server reports PREFILL_TARGET prompt tokens (about 1 token per word)."""
    n = PREFILL_TARGET
    for _ in range(4):
        _, _, pt, _ = b.run(url, model, prefill_prompt(n, uuid.uuid4().hex), 1)
        if pt == PREFILL_TARGET:
            break
        n += PREFILL_TARGET - pt
    return n, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("label"); ap.add_argument("outdir")
    ap.add_argument("--decode", default="")
    ap.add_argument("--prefill", action="store_true")
    ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    model = b.model_id(a.url)
    res = {"engine": a.label, "model": model, "runs": RUNS}

    greedy = {}
    for name, prompt in PROMPTS.items():
        if name == "long":
            continue
        text, n = chat(a.url, model, prompt, b.DECODE_TOKENS)
        greedy[name] = {"text": text, "completion_tokens": n}
        print("greedy", name, n, file=sys.stderr, flush=True)
    with open(os.path.join(a.outdir, "greedy.json"), "w") as f:
        json.dump(greedy, f, indent=1)
    res["greedy_bytes"] = {k: len(v["text"].encode()) for k, v in greedy.items()}

    dec = {}
    for name in [x for x in a.decode.split(",") if x]:
        b.run(a.url, model, PROMPTS[name], b.DECODE_TOKENS)
        runs = [b.run(a.url, model, PROMPTS[name], b.DECODE_TOKENS) for _ in range(RUNS)]
        s = b.spread([r[1] for r in runs])
        dec[name] = {"decode_tok_s": round(s["median"], 2), "min": round(s["min"], 2), "max": round(s["max"], 2),
                     "runs": [round(r[1], 2) for r in runs], "completion_tokens": [r[3] for r in runs]}
        print("decode", name, dec[name]["decode_tok_s"], file=sys.stderr, flush=True)
    res["decode"] = dec

    if a.prefill:
        words, pt = calibrate(a.url, model)
        runs = []
        for _ in range(RUNS + 1):
            ttft, _, ptoks, _ = b.run(a.url, model, prefill_prompt(words, uuid.uuid4().hex), 1)
            runs.append((ttft, ptoks))
        timed = runs[1:]
        rates = sorted(p / t for t, p in timed)
        res["prefill"] = {"prompt_tokens": sorted({p for _, p in timed}), "words": words,
                          "tok_s_median": round(rates[len(rates) // 2], 1), "tok_s_min": round(rates[0], 1),
                          "tok_s_max": round(rates[-1], 1), "ttft_s": [round(t, 3) for t, _ in timed]}
        print("prefill", res["prefill"]["tok_s_median"], res["prefill"]["prompt_tokens"], file=sys.stderr, flush=True)

    if a.long:
        b.run(a.url, model, PROMPTS["long"], 1024)
        runs = [b.run(a.url, model, PROMPTS["long"], 1024) for _ in range(RUNS)]
        s = b.spread([r[1] for r in runs])
        res["long1024"] = {"decode_tok_s": round(s["median"], 2), "min": round(s["min"], 2), "max": round(s["max"], 2),
                           "runs": [round(r[1], 2) for r in runs], "completion_tokens": [r[3] for r in runs]}
        print("long1024", res["long1024"]["decode_tok_s"], file=sys.stderr, flush=True)

    with open(os.path.join(a.outdir, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "greedy_bytes"}, indent=1))


if __name__ == "__main__":
    main()
