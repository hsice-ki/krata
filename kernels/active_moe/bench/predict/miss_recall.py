"""Recall of the experts that MISS the GPU slots (issue #69, step 2 redo for the slot engine).

Only the misses cost CPU time, so the prediction has to find them. Inputs are the traces of recall.py (decode
tokens, layers 1..39). The slot set of a layer is simulated (25 slots per layer, the slot-tuning best):
  oracle  top-25 of exponentially decayed use counts over the tokens before t, refreshed every token (upper bound
          of what a rebalance policy reaches)
  capped  the same ranking, but refreshed every 32 tokens with at most 3 swaps per layer (128 swaps per 32
          positions over 40 layers, the engine's cap); this is close to the engine's hit rate
  static  top-25 of the whole prompt (hindsight, a different upper bound)
Predictors for the experts of layer L, token t (no fitting): P1 = router of L on the RMS-normed layer input;
P2 = the experts of token t-1. Prefetch set of size K is the top-K of the predictor among the experts NOT in the slots.
miss recall = (missed experts found in the prefetch set) / (missed experts). Reported on all 14 prompts (nothing is fitted).
Usage: PYTHONPATH=<llama.cpp>/gguf-py python miss_recall.py --traces DIR --gguf FILE --out JSON
"""
import argparse
import json
import os

import numpy as np

from recall import N_LAYER, TEST, TRAIN, load_prompt, read_gguf, rms_norm

SLOTS, KS, DECAY = 25, (3, 5, 8, 12), 0.98


def slot_sets(ids, mode):
    """ids (T,8) selected per token. Returns bool (T,256): slot membership used when computing token t."""
    T = ids.shape[0]
    out = np.zeros((T, 256), bool)
    cnt = np.zeros(256)
    cur = np.arange(SLOTS)               # stock start: experts 0..S-1
    if mode == "static":
        c = np.bincount(ids.ravel(), minlength=256)
        cur = np.argsort(-c, kind="stable")[:SLOTS]
        out[:, cur] = True
        return out
    for t in range(T):
        if mode == "oracle" and t:
            cur = np.argsort(-cnt, kind="stable")[:SLOTS]
        if mode == "capped" and t and t % 32 == 0:
            want = list(np.argsort(-cnt, kind="stable")[:SLOTS])
            have = set(cur.tolist())
            add = [e for e in want if e not in have][:3]
            drop = [e for e in sorted(have, key=lambda e: cnt[e]) if e not in want][:len(add)]
            have = (have - set(drop)) | set(add)
            cur = np.array(sorted(have))
        out[t, cur] = True
        cnt *= DECAY
        cnt[ids[t]] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    routers, _, norms = read_gguf(a.gguf)
    acc = {}
    for tag in TRAIN + TEST:
        p = load_prompt(os.path.join(a.traces, f"{tag}.bin"))
        for j in range(N_LAYER):
            L = j + 1
            ids = p["ids"][:, j, :]
            T = p["T"]
            sc1 = rms_norm(p["hid"][:, j, :].astype(np.float32), norms[L]) @ routers[L].T   # (T,256)
            prev = np.zeros((T, 256), np.float32)
            np.put_along_axis(prev[1:], ids[:-1], 1.0, axis=1)
            sel = np.zeros((T, 256), bool)
            np.put_along_axis(sel, ids, True, axis=1)
            for mode in ("oracle", "capped", "static"):
                slot = slot_sets(ids, mode)
                miss = sel & ~slot
                hit_rate = (sel & slot).sum() / sel.sum()
                for name, sc in (("P1", sc1), ("P2", prev + 1e-3 * sc1)):
                    masked = np.where(slot, -np.inf, sc)
                    order = np.argsort(-masked, axis=1)
                    for K in KS:
                        pf = np.zeros((T, 256), bool)
                        np.put_along_axis(pf, order[:, :K], True, axis=1)
                        pf &= ~slot
                        r = acc.setdefault((mode, name, K), np.zeros(4))
                        r += [(miss & pf).sum(), miss.sum(), (sel & slot).sum(), sel.sum()]
        print("done", tag, flush=True)
    rows = []
    for (mode, name, K), v in sorted(acc.items()):
        rows.append({"slots": mode, "predictor": name, "K": K, "miss_recall_pct": 100 * v[0] / v[1],
                     "misses_per_token_layer": v[1] / (v[3] / 8), "slot_hit_rate_pct": 100 * v[2] / v[3],
                     "covered_per_token_layer": v[0] / (v[3] / 8)})
        print(rows[-1])
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
