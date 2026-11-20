"""Prefill and decode benchmark for any OpenAI-compatible server (Strata, llama.cpp).

Decode: one fixed short prompt, greedy, 256 output tokens. Decode tokens/s is measured from the first
to the last streamed token.
Prefill: a long prompt (about 2,000 tokens by default) and 1 output token. Prefill tokens/s is the prompt's token
count (from the server's usage report) divided by the time to the first token. Each prefill run starts
with a unique line, so the server cannot reuse a cached prefix from an earlier run.

Default: one warm-up run, then 7 runs per test. The output has the median of the runs and their min and max.
Fast protocol (see test_timing.md): --runs 1 --no-warmup --decode-only, about 10 s of requests.

    python3 bench_server.py http://127.0.0.1:8090 strata
    python3 bench_server.py http://127.0.0.1:8090 strata --runs 1 --no-warmup --decode-only --out decode.json

Flags:
  --runs N          timed runs per test (default 7)
  --no-warmup       skip the warm-up request of each test
  --decode-only     only the decode test (prefill keys are null)
  --prefill-only    only the prefill test (decode keys are null)
  --prefill-tokens N  scale the prefill prompt to about N tokens (default about 2,000). A 512-token probe costs
                    about 3.2 s of PCIe instead of 16.4 s, but it is only valid for changes that do not touch the
                    prompt chunk loop (a chunk of 512 tokens hides the loop). The real count is in prefill_prompt_tokens.
  --out FILE        also write the JSON to FILE

The JSON always has the same keys; a test that was skipped has null values. "protocol" names the settings, for
example "runs=1 warmup=off decode-only".
"""
import argparse
import json
import sys
import time
import urllib.request
import uuid

RUNS, DECODE_TOKENS = 7, 256
DECODE_PROMPT = ("Write a detailed technical explanation of how a mixture-of-experts transformer layer "
                 "routes each token to its experts, including the router, top-k selection, the shared "
                 "expert, and how the outputs are combined. Use several paragraphs.")
PARAGRAPH = ("A mixture-of-experts layer keeps many feed-forward networks and sends each token to a few "
             "of them. A small router scores every expert for the token, keeps the best scores, and "
             "weights each chosen expert's output by its normalized score before adding them up. ")
PREFILL_REPEATS = 45  # about 2,000 tokens with the chat template
PREFILL_TOKENS = 2000  # what PREFILL_REPEATS gives, approximately (the server's count is what is reported)


def model_id(url):
    with urllib.request.urlopen(url + "/v1/models") as r:
        return json.load(r)["data"][0]["id"]


def run(url, model, prompt, max_tokens):
    """Returns (time to first token, decode tokens/s, prompt tokens, completion tokens)."""
    body = json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}],
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; chunks = 0; usage = None
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    first = first or now; last = now; chunks += 1
    usage = usage or {}
    n = usage.get("completion_tokens") or chunks
    tps = (n - 1) / (last - first) if n > 1 and last > first else 0.0
    return first - t0, tps, usage.get("prompt_tokens"), n


def prefill(url, model, repeats=PREFILL_REPEATS):
    """One prefill run. Fails clearly if the server did not report usage.prompt_tokens."""
    r = run(url, model, prefill_prompt(repeats), 1)
    if r[2] is None:
        raise SystemExit(f"error: {url} omitted usage.prompt_tokens in its stream, so prefill speed cannot be "
                         "computed. Check that the server sends a final usage chunk "
                         "(stream_options.include_usage).")
    return r


def spread(xs):
    """Median, min and max of the run results."""
    xs = sorted(xs)
    mid = len(xs) // 2
    med = xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
    return {"median": med, "min": xs[0], "max": xs[-1]}


def prefill_prompt(repeats=PREFILL_REPEATS):
    return f"Run id {uuid.uuid4().hex}.\n\n" + PARAGRAPH * repeats + "\nSummarize the text above in one sentence."


def prefill_repeats(tokens):
    """Paragraph repeats for about `tokens` prompt tokens (the default prompt is PREFILL_REPEATS)."""
    return PREFILL_REPEATS if tokens is None else max(1, round(tokens * PREFILL_REPEATS / PREFILL_TOKENS))


def protocol_name(runs, warmup, decode_only=False, prefill_only=False, prefill_tokens=None):
    parts = [f"runs={runs}", "warmup=on" if warmup else "warmup=off"]
    if decode_only:
        parts.append("decode-only")
    elif prefill_only:
        parts.append("prefill-only")
    if prefill_tokens is not None:
        parts.append(f"prefill-tokens={prefill_tokens}")
    return " ".join(parts)


def measure(url, label, runs=RUNS, warmup=True, decode=True, prefill_on=True, prefill_tokens=None):
    """Runs the selected tests and returns the result dict (the JSON that main prints)."""
    model = model_id(url)
    dec = pre = []
    if decode:
        if warmup:
            run(url, model, DECODE_PROMPT, DECODE_TOKENS)
        dec = [run(url, model, DECODE_PROMPT, DECODE_TOKENS) for _ in range(runs)]
    if prefill_on:
        reps = prefill_repeats(prefill_tokens)
        if warmup:
            prefill(url, model, reps)
        pre = [prefill(url, model, reps) for _ in range(runs)]
    out = {"engine": label, "model": model, "runs": runs,
           "protocol": protocol_name(runs, warmup, decode and not prefill_on, prefill_on and not decode, prefill_tokens)}
    if dec:
        dec_tps, ttft = spread([r[1] for r in dec]), spread([r[0] for r in dec])
        out.update({"decode_tokens": dec[0][3],
                    "decode_tok_s": round(dec_tps["median"], 2),
                    "decode_tok_s_min": round(dec_tps["min"], 2),
                    "decode_tok_s_max": round(dec_tps["max"], 2),
                    "decode_runs_tok_s": [round(r[1], 2) for r in dec],
                    "decode_ttft_s": round(ttft["median"], 3),
                    "decode_ttft_s_min": round(ttft["min"], 3),
                    "decode_ttft_s_max": round(ttft["max"], 3)})
    if pre:
        pre_tps = spread([r[2] / r[0] for r in pre])
        out.update({"prefill_prompt_tokens": pre[0][2],
                    "prefill_tok_s": round(pre_tps["median"], 1),
                    "prefill_tok_s_min": round(pre_tps["min"], 1),
                    "prefill_tok_s_max": round(pre_tps["max"], 1),
                    "prefill_runs_tok_s": [round(r[2] / r[0], 1) for r in pre]})
    return _all_keys(out)


KEYS = ("decode_tokens", "decode_tok_s", "decode_tok_s_min", "decode_tok_s_max", "decode_runs_tok_s",
        "decode_ttft_s", "decode_ttft_s_min", "decode_ttft_s_max", "prefill_prompt_tokens", "prefill_tok_s",
        "prefill_tok_s_min", "prefill_tok_s_max", "prefill_runs_tok_s")


def _all_keys(out):
    """Every key is present; a skipped test has null values."""
    for k in KEYS:
        out.setdefault(k, None)
    return out


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("label")
    p.add_argument("--runs", type=int, default=RUNS, help="timed runs per test (default 7)")
    p.add_argument("--no-warmup", action="store_true", help="skip the warm-up request of each test")
    only = p.add_mutually_exclusive_group()
    only.add_argument("--decode-only", action="store_true")
    only.add_argument("--prefill-only", action="store_true")
    p.add_argument("--prefill-tokens", type=int, help="scale the prefill prompt to about this many tokens")
    p.add_argument("--out", help="also write the JSON to this file")
    a = p.parse_args(argv)
    if a.runs < 1:
        p.error("--runs must be at least 1")
    if a.prefill_tokens is not None and a.prefill_tokens < 1:
        p.error("--prefill-tokens must be at least 1")
    return a


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    res = measure(a.url, a.label, runs=a.runs, warmup=not a.no_warmup, decode=not a.prefill_only,
                  prefill_on=not a.decode_only, prefill_tokens=a.prefill_tokens)
    text = json.dumps(res)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
