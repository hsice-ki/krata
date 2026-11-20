"""One decode request (fast protocol, no warm-up): prints decode tok/s, prompt and completion tokens. usage: decode_one.py URL"""
import os
import sys
sys.path.insert(0, os.path.expanduser("~/krata-work/vram-audit/bench"))
import bench_server as b
url = sys.argv[1]
m = b.model_id(url)
ttft, tps, pt, n = b.run(url, m, b.DECODE_PROMPT, b.DECODE_TOKENS)
print(f"decode_tok_s {tps:.3f} ttft_s {ttft:.3f} prompt_tokens {pt} completion_tokens {n}")
