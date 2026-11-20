"""Greedy completion of a fixed long prompt (the same text for every server), printed with its md5. usage: greedy_prefill.py URL TOKENS

The prompt is the benchmark's paragraph repeated for about TOKENS prompt tokens, with a fixed id line. Prints the
completion; the md5 and the server's prompt token count go to stderr.
"""
import hashlib
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_server as b  # noqa: E402  (same paragraph and settings as the benchmark)

url, tokens = sys.argv[1], int(sys.argv[2])
prompt = ("Run id fixed-greedy-check.\n\n" + b.PARAGRAPH * b.prefill_repeats(tokens)
          + "\nSummarize the text above in one sentence, then list three of its facts.")
body = json.dumps({"model": b.model_id(url), "stream": False, "temperature": 0, "max_tokens": 64,
                   "messages": [{"role": "user", "content": prompt}],
                   "chat_template_kwargs": {"enable_thinking": False}}).encode()
req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    out = json.load(r)
text = out["choices"][0]["message"]["content"]
print(text)
print("md5", hashlib.md5(text.encode("utf-8")).hexdigest(), "prompt_tokens", out["usage"]["prompt_tokens"],
      "completion_tokens", out["usage"]["completion_tokens"], file=sys.stderr)
