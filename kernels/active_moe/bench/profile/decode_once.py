"""One greedy decode of N tokens from the benchmark's decode prompt, for tracing (nsys around this process's
server). Prints a JSON line with time to first token, decode tokens/s and the token count.

Usage: python3 decode_once.py http://127.0.0.1:8091 128
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_server  # noqa: E402  (the benchmark's own request code, same prompt as the table)

url = sys.argv[1]
n = int(sys.argv[2])
model = bench_server.model_id(url)
ttft, tps, prompt_tokens, completion = bench_server.run(url, model, bench_server.DECODE_PROMPT, n)
print(json.dumps({"ttft_s": round(ttft, 4), "decode_tok_s": round(tps, 3), "prompt_tokens": prompt_tokens,
                  "completion_tokens": completion}))
