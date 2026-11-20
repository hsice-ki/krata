"""Greedy completion of the benchmark's decode prompt (non-streaming), printed as text. Usage: greedy.py URL"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bench_server as b  # noqa: E402  (same prompt and settings as the benchmark)

url = sys.argv[1]
model = b.model_id(url)
body = json.dumps({"model": model, "stream": False, "temperature": 0, "max_tokens": b.DECODE_TOKENS,
                   "messages": [{"role": "user", "content": b.DECODE_PROMPT}],
                   "chat_template_kwargs": {"enable_thinking": False}}).encode()
req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    out = json.load(r)
print(out["choices"][0]["message"]["content"])
print("completion_tokens:", out["usage"]["completion_tokens"], file=sys.stderr)
