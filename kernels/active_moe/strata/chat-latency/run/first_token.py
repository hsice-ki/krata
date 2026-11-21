"""First-token time of the running Strata OpenAI server for prompts of several sizes (issue #105).

usage: python3 first_token.py --port 8230 --sizes 32,64,128 --passes 2 [--gen 64] [--out FILE]
--sizes are word counts: the prompt is about 25 tokens longer (chat template and the instruction).

Each request is one streamed chat completion with max_tokens 2, thinking off, temperature 0. The time is from
sending the request to the first streamed text (prompt prefill plus one token). The message is random words
drawn from a seeded list, new for every request, so no request reuses another's prefix. The prompt token count
is the server's usage.prompt_tokens. Output: one line per request, and the rows as JSON lines with --out.
"""
import argparse
import hashlib
import json
import random
import time
import urllib.request

WORDS = (
    "river stone light window paper garden silver engine morning bridge letter forest copper signal "
    "market winter basket candle harbor jacket lantern meadow needle orchard pencil quarry rocket saddle "
    "thread valley wagon yellow anchor blanket cabbage dolphin falcon glacier hammer island jungle kettle "
    "ladder magnet notebook oyster pillow quiver ribbon sparrow tunnel umbrella violin walnut yogurt zipper "
    "the of and to in a is that for it as was with be by on not he this are or his from at which but have"
).split()


def make_message(n_words, seed, ask):
    rng = random.Random(seed)
    return ask + " " + " ".join(rng.choice(WORDS) for _ in range(n_words))


def request(url, model, text, gen):
    body = json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": gen,
                       "messages": [{"role": "user", "content": text}],
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    pieces, usage = [], {}
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = c.get("delta", {}).get("content")
                if piece:
                    first = first or time.perf_counter()
                    last = time.perf_counter()
                    pieces.append(piece)
    n = usage.get("completion_tokens", 0)
    tps = (n - 1) / (last - first) if n > 1 and last and last > first else 0.0
    text = "".join(pieces)
    return (first or time.perf_counter()) - t0, usage.get("prompt_tokens", 0), hashlib.md5(text.encode()).hexdigest(), tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8230)
    ap.add_argument("--sizes", default="13,43,128,365,683,1037")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--gen", type=int, default=2, help="max_tokens; the completion md5 and decode tok/s need more than 2")
    ap.add_argument("--ask", default="Summarise this text in one word:", help="instruction before the random words")
    ap.add_argument("--out")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    with urllib.request.urlopen(url + "/v1/models") as r:
        model = json.load(r)["data"][0]["id"]
    rows = []
    for p in range(1, a.passes + 1):
        for size in (int(s) for s in a.sizes.split(",")):
            ttft, ptok, md5, tps = request(url, model, make_message(size, seed=size * 100 + p, ask=a.ask), a.gen)
            row = {"label": a.label, "pass": p, "words": size, "prompt_tokens": ptok, "first_token_s": round(ttft, 3),
                   "completion_md5": md5, "decode_tok_s": round(tps, 2)}
            rows.append(row)
            print(f"{a.label:10s} pass {p} words {size:5d} prompt {ptok:5d} tok | first token {ttft:6.3f} s | "
                  f"decode {tps:6.2f} tok/s | md5 {md5}", flush=True)
    if a.out:
        with open(a.out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
