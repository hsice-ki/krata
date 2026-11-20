"""Expert prediction: recall@K, precision and prefetch bytes for the predictors of issue #69 (step 2).

Input: the decode traces written by capture_hidden.cpp (one .bin per prompt, records of 9256 bytes, one record per
(generated token, layer 0..39)). Layer 0 is not recorded (its input is the token embedding, not an eval-callback
tensor), so the predictors cover layers 1..39.

Predictors for layer L and token t (the router of layer L is in the GGUF, F32):
  P1  router of layer L applied to the layer input hidden of layer L (available before layer L's attention).
      Ranking = top-K of the logits. No fitting.
  P2  temporal: top-K of the router logits of layer L at token t-1. No fitting.
  P3  union: top-K of P1 plus the 8 experts selected at token t-1 (the set that is prefetched in practice).
  P4  linear pre-gate (ridge regression, layer input hidden -> multi-hot of the selected experts), fitted on the
      train prompts only. Run only if P1 recall@8 on test is under 50% (issue rule); it is run anyway here so the
      decision is visible in the output.

Split: by prompt. Train = c1, r1, ch1, l1, q1, c3, r3. Test = c2, r2, ch2, l2, q2, l3, q3. P1, P2, P3 are reported on both splits.

Recall@K = |predicted set in K slots and actually selected 8| / 8, averaged over tokens (t >= 1 within a prompt).
Precision@K = hits / K. Bytes prefetched per token per layer = (number of predicted experts) * expert bytes of that
layer (gate + up + down, from the GGUF), so the union predictor's cost follows its real set size.

Usage (on the GPU host, with numpy and the gguf-py of the llama.cpp checkout):
  PYTHONPATH=<llama.cpp>/gguf-py python recall.py --traces <dir> --gguf <model.gguf> --out <summary.json>
"""
import argparse
import json
import os

import numpy as np

REC = np.dtype([("gen", "<i4"), ("layer", "<i4"), ("ids", "<i4", (8,)),
                ("logits", "<f4", (256,)), ("hid", "<f4", (2048,))])
N_LAYER = 39                      # layers 1..39 recorded (layer 0 has no input record)
TRAIN = ["c1", "r1", "ch1", "l1", "q1", "c3", "r3"]
TEST = ["c2", "r2", "ch2", "l2", "q2", "l3", "q3"]
KS = (5, 8, 12, 16)   # 5 = whole experts that fit in the 0.3 ms window (l3_prefetch)


def load_prompt(path):
    arr = np.memmap(path, dtype=REC, mode="r")
    T = len(arr) // N_LAYER
    arr = arr[:T * N_LAYER].reshape(T, N_LAYER)
    layers = arr["layer"]
    assert (layers == np.arange(1, N_LAYER + 1)[None, :]).all(), f"layer order broken in {path}"
    assert (arr["gen"][:, 0] == np.arange(T)).all(), f"gen order broken in {path}"
    return {
        "T": T,
        "hid": np.asarray(arr["hid"], dtype=np.float32),       # (T, 39, 2048)
        "logits": np.asarray(arr["logits"], dtype=np.float32),  # (T, 39, 256)
        "ids": np.asarray(arr["ids"], dtype=np.int64),          # (T, 39, 8)
    }


def read_gguf(path):
    from gguf import GGUFReader
    rd = GGUFReader(path, "r")
    routers, bytes_per_expert, norms = {}, {}, {}
    want = {}
    for t in rd.tensors:
        name = t.name
        if name.startswith("blk.") and name.endswith(".post_attention_norm.weight"):
            L = int(name.split(".")[1])
            if 1 <= L <= N_LAYER:
                norms[L] = np.asarray(t.data, dtype=np.float32).reshape(-1)
        if name.startswith("blk.") and name.endswith(".ffn_gate_inp.weight"):
            L = int(name.split(".")[1])
            if 1 <= L <= N_LAYER:
                w = np.asarray(t.data, dtype=np.float32)
                routers[L] = w if w.shape == (256, 2048) else w.T
        for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            if name.startswith("blk.") and name.endswith(f".{kind}.weight"):
                L = int(name.split(".")[1])
                if 1 <= L <= N_LAYER:
                    want.setdefault(L, 0)
                    want[L] += t.n_bytes // 256   # tensor holds 256 experts
    for L in range(1, N_LAYER + 1):
        bytes_per_expert[L] = want[L]   # gate + up + down, bytes per expert
    return routers, bytes_per_expert, norms


def rms_norm(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def topk_rows(scores, K):
    """Indices of the K largest scores per row, descending."""
    idx = np.argpartition(-scores, K - 1, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def hits_in(pred, actual):
    """Number of actually selected experts (per row) that are in the predicted slots. pred may be padded with -1."""
    h = np.zeros(actual.shape[0], dtype=np.int64)
    for j in range(actual.shape[1]):
        h += (pred == actual[:, j:j + 1]).any(axis=1)
    return h


def ridge_fit(X, Y, lam):
    G = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(G, X.T @ Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=10.0)
    args = ap.parse_args()

    routers, bytes_per_expert, norms = read_gguf(args.gguf)
    prompts = {}
    for tag in TRAIN + TEST:
        prompts[tag] = load_prompt(os.path.join(args.traces, f"{tag}.bin"))
    split_of = {t: "train" for t in TRAIN}
    split_of.update({t: "test" for t in TEST})

    # Check that the GGUF router reproduces the logits saved by the capture (the hidden-state alignment check).
    # The captured logits are the router of layer L on the post-attention, normed hidden. We do not capture that
    # tensor. Compare two stand-ins on the captured layer input: raw (no norm) and RMS-normed with the layer's
    # post_attention_norm weight (the attention term is still missing from both).
    err = {"raw": [], "normed": []}
    cos = {"raw": [], "normed": []}
    top8_match = 0
    total = 0
    for tag in prompts:
        p = prompts[tag]
        for j in range(N_LAYER):
            L = j + 1
            ref = p["logits"][:, j, :].astype(np.float64)
            h = p["hid"][:, j, :].astype(np.float64)
            for key, x in (("raw", h), ("normed", rms_norm(h, norms[L].astype(np.float64)))):
                got = x @ routers[L].T.astype(np.float64)
                err[key].append(float(np.mean(np.abs(got - ref)) / np.mean(np.abs(ref))))
                cos[key].append(float(np.mean(np.sum(got * ref, 1) / np.linalg.norm(got, axis=1) /
                                              np.linalg.norm(ref, axis=1))))
            top8_match += int(np.sum(np.sort(topk_rows(ref, 8), axis=1) == np.sort(p["ids"][:, j, :], axis=1)))
            total += p["T"]
    check = {
        "captured_ids_equal_topk_of_logits_rows": f"{top8_match} of {total * 8} (sorted per row; rest are ties)",
        "stand_in_raw_mean_rel_abs_err": float(np.mean(err["raw"])),
        "stand_in_raw_mean_cosine": float(np.mean(cos["raw"])),
        "stand_in_normed_mean_rel_abs_err": float(np.mean(err["normed"])),
        "stand_in_normed_mean_cosine": float(np.mean(cos["normed"])),
    }

    # Results: per predictor, split, K -> per-layer recall and precision.
    res = {}
    fitted = {}

    def record(name, split, K, L, hits_sum, n_tok, pred_sizes_sum):
        key = (name, split, K)
        res.setdefault(key, {}).setdefault(L, [0, 0, 0])
        res[key][L][0] += hits_sum
        res[key][L][1] += n_tok
        res[key][L][2] += pred_sizes_sum

    # P4 fitting: one ridge per layer on the train prompts.
    for j in range(N_LAYER):
        L = j + 1
        Xs, Ys = [], []
        for tag in TRAIN:
            p = prompts[tag]
            X = p["hid"][:, j, :].astype(np.float64)
            Y = np.zeros((p["T"], 256), dtype=np.float64)
            np.put_along_axis(Y, p["ids"][:, j, :], 1.0, axis=1)
            Xs.append(X)
            Ys.append(Y)
        X = np.concatenate(Xs)
        Y = np.concatenate(Ys)
        mu = X.mean(0)
        sd = X.std(0) + 1e-6
        B = ridge_fit((X - mu) / sd, Y - Y.mean(0), args.lam)
        fitted[L] = (mu, sd, B, Y.mean(0))

    for tag in TRAIN + TEST:
        p = prompts[tag]
        split = split_of[tag]
        T = p["T"]
        for j in range(N_LAYER):
            L = j + 1
            actual = p["ids"][:, j, :]
            ok = np.arange(T) >= 1      # predictors that look back need t >= 1
            # P1: router of layer L on the normed layer input (stand-in for the post-attention hidden)
            h_in = p["hid"][:, j, :].astype(np.float64)
            scores1 = rms_norm(h_in, norms[L].astype(np.float64)) @ routers[L].T.astype(np.float64)
            top1 = topk_rows(scores1, 16)
            # P1raw: same router on the raw layer input (ablation)
            top1r = topk_rows(h_in @ routers[L].T.astype(np.float64), 16)
            # P2: previous token's logits ranking
            prev_logits = np.vstack([p["logits"][:1, j, :], p["logits"][:-1, j, :]])
            top2 = topk_rows(prev_logits, 16)
            prev_ids = np.vstack([p["ids"][:1, j, :], p["ids"][:-1, j, :]])
            for K in KS:
                a = actual[ok]
                h1 = hits_in(top1[ok, :K], a)
                record("P1 router on normed layer input", split, K, L, int(h1.sum()), int(ok.sum()), int(ok.sum()) * K)
                h1r = hits_in(top1r[ok, :K], a)
                record("P1raw router on raw layer input", split, K, L, int(h1r.sum()), int(ok.sum()),
                       int(ok.sum()) * K)
                h2 = hits_in(top2[ok, :K], a)
                record("P2 temporal (prev logits)", split, K, L, int(h2.sum()), int(ok.sum()), int(ok.sum()) * K)
                # P3: top-K of P1 plus the previous token's 8 experts (padded to K + 8 slots)
                union = np.concatenate([top1[ok, :K], prev_ids[ok]], axis=1)
                h3 = hits_in(union, a)
                n_union = np.array([len(set(r.tolist())) for r in union])
                record("P3 union (P1 top-K + prev 8)", split, K, L, int(h3.sum()), int(ok.sum()),
                       int(n_union.sum()))
            # P4 (fitted on train, evaluated on test only)
            if split == "test":
                mu, sd, B, ymean = fitted[L]
                s4 = ((p["hid"][:, j, :].astype(np.float64) - mu) / sd) @ B + ymean
                top4 = topk_rows(s4, 16)
                for K in KS:
                    h4 = hits_in(top4[ok, :K], actual[ok])
                    record("P4 linear pre-gate (ridge)", split, K, L, int(h4.sum()), int(ok.sum()),
                           int(ok.sum()) * K)

    # Summaries
    out = {"check": check, "splits": {"train": TRAIN, "test": TEST},
           "tokens": {t: prompts[t]["T"] for t in prompts},
           "expert_bytes_per_layer": {str(L): bytes_per_expert[L] for L in range(1, N_LAYER + 1)},
           "predictors": {}}
    for (name, split, K), per_layer in sorted(res.items()):
        layers = sorted(per_layer)
        rec_l = []
        prec_l = []
        bytes_l = []
        for L in layers:
            hs, nt, ps = per_layer[L]
            rec_l.append(100.0 * hs / (8 * nt))
            prec_l.append(100.0 * hs / max(ps, 1))
            bytes_l.append(ps / nt * bytes_per_expert[L])
        d = out["predictors"].setdefault(name, {}).setdefault(split, {})
        d[f"K={K}"] = {
            "recall_mean_pct": float(np.mean(rec_l)),
            "recall_min_layer_pct": float(np.min(rec_l)),
            "recall_max_layer_pct": float(np.max(rec_l)),
            "precision_mean_pct": float(np.mean(prec_l)),
            "bytes_prefetched_per_layer_mb_mean": float(np.mean(bytes_l)) / 1e6,
            "bytes_prefetched_per_layer_mb_by_layer": [round(b / 1e6, 4) for b in bytes_l],
            "recall_by_layer_pct": [round(r, 2) for r in rec_l],
            "layers": [L for L in layers],
        }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    print("check:", json.dumps(check))
    for name in out["predictors"]:
        for split in ("test", "train"):
            if split not in out["predictors"][name]:
                continue
            row = out["predictors"][name][split]
            cells = []
            for K in KS:
                c = row[f"K={K}"]
                cells.append(f"K={K}: recall {c['recall_mean_pct']:.1f}% (layers {c['recall_min_layer_pct']:.0f}"
                             f" to {c['recall_max_layer_pct']:.0f}), precision {c['precision_mean_pct']:.1f}%,"
                             f" {c['bytes_prefetched_per_layer_mb_mean']:.2f} MB/layer")
            print(f"{name} [{split}]")
            for c in cells:
                print("   ", c)


if __name__ == "__main__":
    main()
