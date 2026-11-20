"""Expert reuse across consecutive decode tokens (for speculative or multi-token verify passes).

For a window of k consecutive tokens of one prompt, the CPU runs each distinct (layer, expert) pair once per layer
(a verify pass computes the union of the window's routes). Reports, for k = 1, 2, 3, 4, 8:
  union_per_layer   mean number of distinct experts per layer in a window (k = 1: 8)
  cost_per_token    union_per_layer / k: expert activations per token the CPU must compute
  reuse_share       1 - cost_per_token / 8: fraction of expert work saved per token by sharing
Only the CPU layers (0-29) are counted, as llama.cpp --n-cpu-moe 30 places them.
Usage: python reuse_routes.py routes_dir [cpu_layers]
"""
import glob
import os
import sys

from analyze_routes import load, tokens_of

CPU_LAYERS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
DATA = load(sys.argv[1])
out = {}
for k in (1, 2, 3, 4, 8):
    unions = []
    for tag, seq in DATA.items():
        toks = tokens_of(seq)
        for i in range(0, len(toks) - k + 1):
            window = toks[i:i + k]
            per_layer = []
            for L in range(CPU_LAYERS):
                s = set()
                for tok in window:
                    s.update(tok[L][1])
                per_layer.append(len(s))
            unions.append(sum(per_layer) / CPU_LAYERS)
    mean_union = sum(unions) / len(unions)
    out[k] = {"windows": len(unions), "union_per_layer": round(mean_union, 3),
              "cost_per_token": round(mean_union / k, 3), "reuse_share": round(1 - mean_union / k / 8, 4)}
    print(k, out[k])
