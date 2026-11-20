"""Prefill and decode benchmark for any OpenAI-compatible server (Strata, llama.cpp).

Decode: one fixed short prompt, greedy, 256 output tokens. Decode tokens/s is measured from the first
to the last streamed token.
Prefill: a long prompt (about 2,000 tokens) and 1 output token. Prefill tokens/s is the prompt's token
count (from the server's usage report) divided by the time to the first token. Each prefill run starts
with a unique line, so the server cannot reuse a cached prefix from an earlier run.

Each test: one warm-up run, then the median of 3 runs.
Usage: python3 bench_server.py http://127.0.0.1:8090 strata
"""
import json, sys, time, urllib.request, uuid

RUNS, DECODE_TOKENS = 3, 256
DECODE_PROMPT = ("Write a detailed technical explanation of how a mixture-of-experts transformer layer "
                 "routes each token to its experts, including the router, top-k selection, the shared "
                 "expert, and how the outputs are combined. Use several paragraphs.")
PARAGRAPH = ("A mixture-of-experts layer keeps many feed-forward networks and sends each token to a few "
             "of them. A small router scores every expert for the token, keeps the best scores, and "
             "weights each chosen expert's output by its normalized score before adding them up. ")
PREFILL_REPEATS = 45  # about 2,000 tokens with the chat template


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


def prefill(url, model):
    """One prefill run. Fails clearly if the server did not report usage.prompt_tokens."""
    r = run(url, model, prefill_prompt(), 1)
    if r[2] is None:
        raise SystemExit(f"error: {url} omitted usage.prompt_tokens in its stream, so prefill speed cannot be "
                         "computed. Check that the server sends a final usage chunk "
                         "(stream_options.include_usage).")
    return r


def median(xs):
    return sorted(xs)[len(xs) // 2]


def prefill_prompt():
    return f"Run id {uuid.uuid4().hex}.\n\n" + PARAGRAPH * PREFILL_REPEATS + "\nSummarize the text above in one sentence."


def main():
    url, label = sys.argv[1], sys.argv[2]
    model = model_id(url)
    run(url, model, DECODE_PROMPT, DECODE_TOKENS)  # warm-up
    dec = [run(url, model, DECODE_PROMPT, DECODE_TOKENS) for _ in range(RUNS)]
    prefill(url, model)  # warm-up
    pre = [prefill(url, model) for _ in range(RUNS)]
    prompt_tokens = pre[0][2]
    print(json.dumps({"engine": label, "model": model,
                      "decode_tokens": dec[0][3], "decode_tok_s": round(median([r[1] for r in dec]), 2),
                      "decode_runs_tok_s": [round(r[1], 2) for r in dec],
                      "decode_ttft_s": round(median([r[0] for r in dec]), 3),
                      "prefill_prompt_tokens": prompt_tokens,
                      "prefill_tok_s": round(median([r[2] / r[0] for r in pre]), 1),
                      "prefill_runs_tok_s": [round(r[2] / r[0], 1) for r in pre]}))


if __name__ == "__main__":
    main()
