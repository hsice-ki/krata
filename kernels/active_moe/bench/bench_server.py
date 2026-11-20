"""Decode benchmark for any OpenAI-compatible server (Strata, llama.cpp).

Same prompt, greedy, fixed output length. Reports time to first token and decode tokens/s
measured from the first to the last streamed token.
"""
import json, sys, time, urllib.request

URL, LABEL = sys.argv[1], sys.argv[2]
RUNS, MAX_TOKENS = 3, 256
PROMPT = ("Write a detailed technical explanation of how a mixture-of-experts transformer layer "
          "routes each token to its experts, including the router, top-k selection, the shared "
          "expert, and how the outputs are combined. Use several paragraphs.")


def model_id():
    with urllib.request.urlopen(URL + "/v1/models") as r:
        return json.load(r)["data"][0]["id"]


def run(model):
    body = json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": MAX_TOKENS,
                       "messages": [{"role": "user", "content": PROMPT}],
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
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
    n = (usage or {}).get("completion_tokens") or chunks
    return first - t0, (n - 1) / (last - first), n


model = model_id()
run(model)  # warmup
res = [run(model) for _ in range(RUNS)]
ttft = sorted(r[0] for r in res)[RUNS // 2]
tps = sorted(r[1] for r in res)[RUNS // 2]
print(json.dumps({"engine": LABEL, "model": model, "tokens": res[0][2],
                  "ttft_s": round(ttft, 3), "decode_tok_s": round(tps, 2),
                  "runs_tok_s": [round(r[1], 2) for r in res]}))
