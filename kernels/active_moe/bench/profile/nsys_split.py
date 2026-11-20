"""Per-token split of GPU time from an nsys SQLite export (nsys export --type sqlite).

A token is the span between two logits copies: the decode step ends with a device-to-host copy of the logits
(about 248,320 fp32 values, about 1 MB). The prefill's copy is skipped (the first marker).

For each decode token:
  wall      time between the token's marker and the previous one (ms)
  kern      union of kernel intervals on the GPU (ms): GPU busy time
  h2d, d2h  memcpy time and bytes (the copy engine intervals, ms and MB)
  gaps      the rest of the token: no kernel and no copy running (ms), and how many gaps are longer than 20 us
Prints the mean over the decode tokens (the first two are dropped) and writes per-token rows to a JSON file.

Usage: python nsys_split.py report.sqlite out.json [logits|tokid4] [--kernels]
  logits  (default, llama.cpp): the token marker is the logits copy. tokid4 (Strata): the 4-byte token id copy.
  --kernels prints the top kernel names.
"""
import collections
import json
import sqlite3
import sys

LOGITS_MIN, LOGITS_MAX = 900_000, 1_100_000
COPY_HTOD, COPY_DTOH = 1, 2


def load(path):
    con = sqlite3.connect(path)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    kernels = []
    for s, e, n in con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"):
        kernels.append((s, e, names.get(n, str(n))))
    copies = []
    for s, e, b, k in con.execute("SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"):
        copies.append((s, e, b, k))
    con.close()
    return kernels, copies


def union_ms(intervals, lo, hi):
    """Total length of the union of intervals clipped to [lo, hi], in ns."""
    total = 0
    cur_s = cur_e = None
    for s, e in sorted(intervals):
        s, e = max(s, lo), min(e, hi)
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def gaps_over(intervals, lo, hi, min_ns=20_000):
    """Idle gaps inside [lo, hi] (no kernel and no copy running). Returns (total_ns, count_over_min)."""
    total = 0
    count = 0
    t = lo
    for s, e in sorted(intervals):
        if s > t:
            g = min(s, hi) - t
            if g > 0:
                total += g
                count += g >= min_ns
        t = max(t, min(e, hi))
        if t >= hi:
            break
    if hi > t:
        g = hi - t
        total += g
        count += g >= min_ns
    return total, count


def main():
    path, out_json = sys.argv[1], sys.argv[2]
    kernels, copies = load(path)
    # token marker: the logits copy (llama.cpp, about 1 MB), or a 4-byte copy of the sampled token id (Strata)
    mode = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "logits"
    if mode == "logits":
        markers = [s for s, e, b, k in copies if k == COPY_DTOH and LOGITS_MIN <= b <= LOGITS_MAX]
    else:
        markers = [s for s, e, b, k in copies if k == COPY_DTOH and b == 4]
    print(f"kernels={len(kernels)} copies={len(copies)} logits_markers={len(markers)}")
    if len(markers) < 3:
        sys.exit("too few token markers")
    rows = []
    for i in range(1, len(markers)):
        lo = markers[i - 1]
        hi = markers[i]
        k_iv = [(s, e) for s, e, _ in kernels if e > lo and s < hi]
        c_iv = [(s, e) for s, e, b, k in copies if e > lo and s < hi]
        busy_k = union_ms(k_iv, lo, hi)
        busy_c = union_ms(c_iv, lo, hi)
        busy_all = union_ms(k_iv + c_iv, lo, hi)
        gap_ns, gap_n = gaps_over(k_iv + c_iv, lo, hi)
        h2d = [(s, e, b) for s, e, b, k in copies if k == COPY_HTOD and lo <= s < hi]
        d2h = [(s, e, b) for s, e, b, k in copies if k == COPY_DTOH and lo <= s < hi and b != 4 and not (LOGITS_MIN <= b <= LOGITS_MAX)]
        rows.append({
            "token": i - 1,
            "wall_ms": (hi - lo) / 1e6,
            "kernel_busy_ms": busy_k / 1e6,
            "copy_busy_ms": busy_c / 1e6,
            "any_busy_ms": busy_all / 1e6,
            "gap_ms": gap_ns / 1e6,
            "gaps_over_20us": gap_n,
            "n_kernels": len(k_iv),
            "n_copies": len(c_iv),
            "htod_mb": sum(b for _, _, b in h2d) / 1e6,
            "htod_ms": sum(e - s for s, e, _ in h2d) / 1e6,
            "dtoh_small_mb": sum(b for _, _, b in d2h) / 1e6,
            "dtoh_small_ms": sum(e - s for s, e, _ in d2h) / 1e6,
        })
    keep = rows[2:] if len(rows) > 4 else rows
    keys = [k for k in keep[0] if k != "token"]
    mean = {k: sum(r[k] for r in keep) / len(keep) for k in keys}
    print(f"decode tokens used: {len(keep)} (first two dropped)")
    for k in keys:
        print(f"  {k:18s} {mean[k]:10.3f}")
    with open(out_json, "w") as f:
        json.dump({"source": path, "mean": mean, "tokens": rows}, f, indent=1)
    if "--kernels" in sys.argv:
        cnt = collections.Counter()
        tm = collections.Counter()
        for s, e, n in kernels:
            cnt[n] += 1
            tm[n] += e - s
        for n, t in tm.most_common(25):
            print(f"{t / 1e6 / max(1, len(rows)):9.3f} ms/token {cnt[n] / max(1, len(rows)):8.1f} calls/token  {n[:110]}")


if __name__ == "__main__":
    main()
