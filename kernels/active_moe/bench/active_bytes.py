"""Weight bytes one decode token reads from a Qwen3.6-35B-A3B GGUF (top-8 routed experts plus everything else)."""
import json, sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
experts = dense = embed = 0
for t in r.tensors:
    n = int(t.n_bytes)
    if t.name.startswith("token_embd"):
        embed += n // int(t.shape[-1])         # one row per token
    elif "_exps" in t.name:
        experts += n * 8 // int(t.shape[-1])   # 8 of 256 experts
    elif not t.name.startswith(("mtp", "v.", "mm.")):
        dense += n
tot = experts + dense + embed
print(json.dumps({"routed_expert_bytes": experts, "other_bytes": dense, "embed_row_bytes": embed,
                  "total_bytes_per_token": tot, "total_gb": round(tot / 1e9, 3)}))
