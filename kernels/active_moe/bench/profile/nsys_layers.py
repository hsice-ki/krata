"""Per-layer split of one decode token from an nsys SQLite export (node-level CUDA graph tracing).

Layer boundaries: llama.cpp runs one top-k routing kernel per layer (`topk_moe_cuda`, 40 per token), so the
k-th such kernel of a token starts layer k-1. Kernels before the first one belong to the token's head
(embedding and the first norm), and copies and idle time are assigned to the layer they fall in.
For each layer, over the decode tokens (first two dropped):
  busy   union of GPU kernel and copy intervals (ms)
  gap    idle time (no kernel, no copy) inside the layer's span (ms)
  span   layer span from its first event to the next layer's first event (ms)
  htod   host-to-device bytes (MB)
Also writes the raw per-layer start and end times of three consecutive tokens (for a timeline plot).

Usage: python nsys_layers.py report.sqlite out.json [marker_kernel] [logits|tokid4]
"""
import json
import sqlite3
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from nsys_split import COPY_HTOD, LOGITS_MAX, LOGITS_MIN, union_ms  # noqa: E402

N_LAYERS = 40


def main():
    path, out_json = sys.argv[1], sys.argv[2]
    marker = sys.argv[3] if len(sys.argv) > 3 else "topk_moe_cuda"
    tok_mode = sys.argv[4] if len(sys.argv) > 4 else "logits"
    con = sqlite3.connect(path)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    events = []   # (start, end, kind, bytes, name)
    for s, e, n in con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"):
        nm = names.get(n, str(n))
        events.append((s, e, "k", 0, nm))
    for s, e, b, k in con.execute("SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"):
        events.append((s, e, "c%d" % k, b, ""))
    con.close()
    events.sort()
    if tok_mode == "logits":
        logits = [s for s, e, kind, b, n in events if kind == "c2" and LOGITS_MIN <= b <= LOGITS_MAX]
    else:
        logits = [s for s, e, kind, b, n in events if kind == "c2" and b == 4]
    tokens = []
    for i in range(1, len(logits)):
        lo, hi = logits[i - 1], logits[i]
        ev = [x for x in events if x[1] > lo and x[0] < hi]
        # layer index per event
        layer = -1
        seen = 0
        assigned = []
        for s, e, kind, b, nm in ev:
            if kind == "k" and marker in nm:
                seen += 1
                layer = seen - 1
            assigned.append((layer, s, e, kind, b))
        per = {}
        for L in range(-1, N_LAYERS):
            evs = [a for a in assigned if a[0] == L]
            if not evs:
                continue
            s0 = min(a[1] for a in evs)
            e1 = max(a[2] for a in evs)
            iv = [(a[1], a[2]) for a in evs]
            busy = union_ms(iv, s0, e1)
            span_end = e1
            per[L] = {"busy": busy, "span": span_end - s0, "start": s0, "end": e1,
                      "htod": sum(a[4] for a in evs if a[3] == "c%d" % COPY_HTOD)}
        for L in per:
            # gap inside the layer's span: no kernel and no copy running
            ivs = sorted((a[1], a[2]) for a in assigned if a[0] == L)
            per[L]["gap"] = per[L]["span"] - union_ms(ivs, per[L]["start"], per[L]["end"])
        tokens.append({"lo": lo, "hi": hi, "layers": per})
    keep = tokens[2:]
    rows = []
    for L in range(-1, N_LAYERS):
        vals = [t["layers"][L] for t in keep if L in t["layers"]]
        if not vals:
            continue
        n = len(vals)
        rows.append({
            "layer": L,
            "busy_ms": round(sum(v["busy"] for v in vals) / n / 1e6, 4),
            "gap_ms": round(sum(v["gap"] for v in vals) / n / 1e6, 4),
            "span_ms": round(sum(v["span"] for v in vals) / n / 1e6, 4),
            "htod_mb": round(sum(v["htod"] for v in vals) / n / 1e6, 4),
        })
    tot_busy = sum(r["busy_ms"] for r in rows)
    tot_gap = sum(r["gap_ms"] for r in rows)
    print(f"decode tokens: {len(keep)}; per-token busy {tot_busy:.3f} ms, gap {tot_gap:.3f} ms, "
          f"token wall {sum((t['hi'] - t['lo']) for t in keep) / len(keep) / 1e6:.3f} ms")
    print(f"{'layer':>6} {'busy_ms':>9} {'gap_ms':>9} {'span_ms':>9} {'htod_MB':>8}")
    for r in rows:
        print(f"{r['layer']:>6} {r['busy_ms']:>9.4f} {r['gap_ms']:>9.4f} {r['span_ms']:>9.4f} {r['htod_mb']:>8.4f}")
    # timeline of three consecutive tokens, times relative to each token's start
    timeline = []
    for t in keep[:3]:
        base = t["lo"]
        timeline.append({str(L): {"start_ms": round((v["start"] - base) / 1e6, 4),
                                  "end_ms": round((v["end"] - base) / 1e6, 4),
                                  "busy_ms": round(v["busy"] / 1e6, 4), "gap_ms": round(v["gap"] / 1e6, 4)}
                         for L, v in t["layers"].items()})
    with open(out_json, "w") as f:
        json.dump({"source": path, "marker": marker, "per_layer_mean": rows, "timeline_3_tokens": timeline}, f, indent=1)


if __name__ == "__main__":
    main()
