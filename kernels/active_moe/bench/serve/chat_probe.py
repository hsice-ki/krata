"""Realistic chat against the running server: a multi-turn conversation, streamed, with time to first token and decode tok/s per turn.
usage: python3 chat_probe.py [rounds]   (round 2 repeats the same conversation to show the effect of warmed expert slots)"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("PROBE_URL", "http://127.0.0.1:8080")
OUT = os.environ.get("PROBE_OUT")   # a JSON file with one row per turn (slot_session.py)
ROWS = []
TURNS = [
    "hi",
    "What is the difference between a process and a thread?",
    "Can you give me a short Python example that shows both?",
    "Explain that last example line by line.",
    "Write a haiku about GPUs.",
    "What should I cook tonight with chicken, rice and broccoli?",
]
TURNS = TURNS[:int(os.environ.get("PROBE_N", "6"))]   # PROBE_N=3: the first three turns (prefix reuse runs)


def model():
    with urllib.request.urlopen(URL + "/v1/models") as r:
        return json.load(r)["data"][0]["id"]


def turn(m, messages):
    body = json.dumps({"model": m, "stream": True, "temperature": 0, "max_tokens": 300, "messages": messages,
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    text, usage = [], {}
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
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    n = usage.get("completion_tokens", 0)
    ttft = (first or time.perf_counter()) - t0
    tps = (n - 1) / (last - first) if first and last and last > first and n > 1 else 0.0
    return "".join(text), usage.get("prompt_tokens", 0), n, ttft, tps


m = model()
for rnd in range(1, int(sys.argv[1] if len(sys.argv) > 1 else 2) + 1):
    print(f"--- round {rnd}")
    messages = []
    for q in TURNS:
        messages.append({"role": "user", "content": q})
        reply, p, n, ttft, tps = turn(m, messages)
        messages.append({"role": "assistant", "content": reply})
        ROWS.append({"round": rnd, "turn": q[:24], "prompt_tokens": p, "reply_tokens": n, "first_token_s": ttft, "tok_s": tps})
        print(f"prompt {p:4d} tok | reply {n:3d} tok | first token {ttft:5.2f} s | {tps:5.1f} tok/s | {q[:44]!r}")
        if rnd == 1 and q.startswith("Write a haiku"):
            print("   sample reply:", reply.replace("\n", " / ")[:120])
if OUT:
    json.dump(ROWS, open(OUT, "w"), indent=1)
