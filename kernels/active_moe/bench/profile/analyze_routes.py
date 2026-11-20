"""Routing skew from real decode routes (route_capture output, one line per generated token and layer:
"<prompt_tag> <gen_index> <layer> <id0> ... <id7>").

Reports:
  1. Concentration: share of all routed activations that the top-k (layer, expert) pairs cover.
  2. Hit rate of a VRAM-resident expert set vs VRAM budget (0.5, 1, 2, 3 GB), for:
       static-global   the N most used (layer, expert) pairs of the tuning prompts, one pool for all layers
       static-layer    the same, but N/40 slots per layer (every layer gets the same count)
       lru-global      a least-recently-used cache of N (layer, expert) slots, filled on demand, over the test
                       prompts in order (the cache carries over from one prompt to the next, as in a server)
       oracle-static   the N most used pairs of the test prompts themselves (upper bound, not reachable online)
  Hot sets are chosen on one prompt set (A) and tested on the other (B); the split is run both ways.

One expert is gate + up + down: about 1.9 MB in this GGUF (gate and up Q4_K at 0.59 MB each, down Q5_K or Q6_K
at 0.72 to 0.86 MB). A budget of G GB holds floor(G * 1e9 / 1.9e6) experts.

Usage: python analyze_routes.py routes_dir [--json out.json]
"""
import collections
import glob
import json
import os
import sys

N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
EXPERT_MB = 1.9e6
BUDGETS_GB = [0.5, 1.0, 2.0, 3.0]
# Layers whose experts live in system RAM. llama.cpp --n-cpu-moe 30 keeps layers 0-29 on the CPU and layers 30-39 on
# the GPU, so a VRAM set only helps the CPU layers. Strata (0 of 256 experts in VRAM) has all 40 on the CPU.
CPU_LAYERS = int(__import__("os").environ.get("CPU_LAYERS", "30"))
# estimated CPU time per expert activation (ms): one layer's CPU phase (gap) divided by its 8 experts; see profile.md
MS_PER_CPU_ACTIVATION = float(__import__("os").environ.get("MS_PER_CPU_ACTIVATION", "0.1"))


def load(route_dir):
    """Returns {tag: [(gen, layer, (ids...)), ...]} in file order, decode steps only."""
    data = collections.OrderedDict()
    for path in sorted(glob.glob(os.path.join(route_dir, "routes_*.txt"))):
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) != 3 + TOP_K:
                    continue
                tag, gen, layer = p[0], int(p[1]), int(p[2])
                ids = tuple(int(x) for x in p[3:])
                data.setdefault(tag, []).append((gen, layer, ids))
    return data


def tokens_of(seq):
    """Groups a tag's records into tokens: list of [ (layer, ids) for layer 0..39 ]."""
    by_gen = collections.OrderedDict()
    for gen, layer, ids in seq:
        by_gen.setdefault(gen, {})[layer] = ids
    out = []
    for gen in sorted(by_gen):
        row = by_gen[gen]
        if len(row) == N_LAYERS:
            out.append([(layer, row[layer]) for layer in range(N_LAYERS)])
    return out


def counts(tokens):
    c = collections.Counter()
    for tok in tokens:
        for layer, ids in tok:
            for e in ids:
                c[(layer, e)] += 1
    return c


def concentration(tokens):
    c = counts(tokens)
    total = sum(c.values())
    vals = sorted(c.values(), reverse=True)
    out = {}
    for k in (16, 32, 64, 128, 256, 512, 1024, 2048):
        out[f"top_{k}_pairs_share"] = round(sum(vals[:k]) / total, 4)
    # per layer: share of that layer's activations covered by its 8, 16, 32 most used experts
    per_layer = {8: [], 16: [], 32: []}
    per = collections.defaultdict(collections.Counter)
    for (layer, e), n in c.items():
        per[layer][e] = n
    for layer in range(N_LAYERS):
        cc = sorted(per[layer].values(), reverse=True)
        s = sum(cc)
        for k in per_layer:
            per_layer[k].append(sum(cc[:k]) / s)
    for k in per_layer:
        out[f"layer_top_{k}_of_256_share_mean"] = round(sum(per_layer[k]) / N_LAYERS, 4)
        out[f"layer_top_{k}_of_256_share_min"] = round(min(per_layer[k]), 4)
        out[f"layer_top_{k}_of_256_share_max"] = round(max(per_layer[k]), 4)
    out["distinct_pairs_used"] = len(c)
    out["activations"] = total
    return out


def hot_static_global(c, n):
    return {k for k, _ in c.most_common(n)}


def hot_static_layer(c, n):
    per = collections.defaultdict(list)
    for (layer, e), v in c.items():
        per[layer].append((v, e))
    slots = max(1, n // N_LAYERS)
    hot = set()
    for layer in range(N_LAYERS):
        for v, e in sorted(per[layer], reverse=True)[:slots]:
            hot.add((layer, e))
    return hot


def hit_rate(tokens, hot):
    hits = total = 0
    for tok in tokens:
        for layer, ids in tok:
            for e in ids:
                total += 1
                hits += (layer, e) in hot
    return hits / total


def lru_hit_rate(seqs, n):
    """seqs: list of token lists (one per prompt, in order). Cache of n slots, carried across prompts."""
    cache = collections.OrderedDict()
    hits = total = 0
    for tokens in seqs:
        for tok in tokens:
            for layer, ids in tok:
                for e in ids:
                    key = (layer, e)
                    total += 1
                    if key in cache:
                        hits += 1
                        cache.move_to_end(key)
                    else:
                        cache[key] = True
                        if len(cache) > n:
                            cache.popitem(last=False)
    return hits / total


def cpu_only(tokens):
    """Keeps only the (layer, ids) entries of layers that run on the CPU."""
    return [[(layer, ids) for layer, ids in tok if layer < CPU_LAYERS] for tok in tokens]


def split_eval(sets_tune, sets_test, label):
    tune_tokens = cpu_only([t for tag in sets_tune for t in tokens_of(DATA[tag])])
    c_tune = counts(tune_tokens)
    test_seqs = [cpu_only(tokens_of(DATA[tag])) for tag in sets_test]
    test_tokens = [t for seq in test_seqs for t in seq]
    c_test = counts(test_tokens)
    cpu_acts = len(test_tokens) and sum(len(ids) for tok in test_tokens for _, ids in tok) / len(test_tokens)
    rows = []
    for gb in BUDGETS_GB:
        n = int(gb * 1e9 // EXPERT_MB)
        g = hit_rate(test_tokens, hot_static_global(c_tune, n))
        lyr = hit_rate(test_tokens, hot_static_layer(c_tune, n))
        lru = lru_hit_rate(test_seqs, n)
        ora = hit_rate(test_tokens, hot_static_global(c_test, n))
        misses_tok = (1 - g) * cpu_acts
        rows.append({"budget_gb": gb, "slots": n, "static_global": round(g, 4), "static_layer": round(lyr, 4),
                     "lru_global": round(lru, 4), "oracle_static_global": round(ora, 4),
                     "cpu_expert_activations_per_token": round(cpu_acts, 1),
                     "ram_experts_per_token_static_global": round(misses_tok, 1),
                     "est_ms_saved_per_token_static_global": round(g * cpu_acts * MS_PER_CPU_ACTIVATION, 2),
                     "est_ms_saved_per_token_oracle": round(ora * cpu_acts * MS_PER_CPU_ACTIVATION, 2)})
    tokens_test = len(test_tokens)
    return {"label": label, "tune": sets_tune, "test": sets_test, "test_tokens": tokens_test, "rows": rows}


DATA = {}

if __name__ == "__main__":
    route_dir = sys.argv[1]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    DATA.update(load(route_dir))
    tags = list(DATA.keys())
    gen_tokens = {t: len(tokens_of(DATA[t])) for t in tags}
    print(json.dumps({"prompts": tags, "complete_tokens_per_prompt": gen_tokens,
                      "total_complete_tokens": sum(gen_tokens.values())}, indent=1))
    all_tokens = [t for tag in tags for t in tokens_of(DATA[tag])]
    conc = concentration(all_tokens)
    print(json.dumps({"concentration_all_prompts": conc}, indent=1))
    result = {"expert_mb": EXPERT_MB / 1e6, "top_k": TOP_K, "cpu_layers": CPU_LAYERS,
              "ms_per_cpu_activation_est": MS_PER_CPU_ACTIVATION, "concentration": conc, "splits": []}
    A = ["p1", "p2", "p3"]
    B = ["p4", "p5", "p6"]
    if all(t in DATA for t in A + B):
        result["splits"].append(split_eval(A, B, "tune p1-p3, test p4-p6"))
        result["splits"].append(split_eval(B, A, "tune p4-p6, test p1-p3"))
    for s in result["splits"]:
        print(json.dumps(s, indent=1))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(result, f, indent=1)
