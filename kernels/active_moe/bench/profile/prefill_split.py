"""Time split of one traced prefill request from an nsys SQLite export (`nsys export --type sqlite`).

The report must hold one request only (prefill_run.sh brackets it with nsys start and stop). Over the span from the
first to the last GPU record:
  span        last record end minus first record start (ms)
  kernel      union of kernel intervals: GPU busy with kernels (ms)
  copy        union of copy intervals (ms), with the H2D and D2H bytes and their own busy time
  idle        span minus the union of kernels and copies (ms), and the idle gaps longer than 20 us
Kernels are grouped by name pattern (see CATEGORIES). The grouping is a heuristic over the kernel names, so the
per-group numbers are a reading of the names, not a measurement of a layer or a matmul.

Usage: python prefill_split.py report.sqlite out.json [--top 30]
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nsys_split import COPY_DTOH, COPY_HTOD, gaps_over, load, union_ms  # noqa: E402

# first match wins; names are the demangled kernel names of the engine and of llama.cpp (ggml) kernels
CATEGORIES = [
    ("expert MoE kernels (fused_q36 native_kernel, k_moe_out)", r"native_kernel|k_moe_out"),
    ("expert MMQ / grouped int8", r"mmq|MMQ|mul_mat_q|grouped|moe_fused|native_expert|expert_i8|i8_gemm|q4k_mm"),
    ("dequant / f32-to-f16 conversion", r"dequant|k_to_f16|to_f16|cvt"),
    ("router / routing", r"route|topk|top_k|softmax_topk|k_route|group_entries"),
    ("attention", r"attn|attention|flash|fattn|rope|kv_"),
    ("linear attention (gated delta)", r"delta|gdn|conv1d|ssm|gated"),
    ("dense GEMM (fp16/cublas)", r"gemm|cutlass|cublas|wmma|mma|sgemm|hgemm"),
    ("norm / elementwise", r"norm|rms|add|mul_|silu|swiglu|scale|copy_|cpy|quant|set_rows|fill|memset"),
]


def categorize(name):
    for label, pat in CATEGORIES:
        if re.search(pat, name):
            return label
    return "other"


def main():
    path, out_json = sys.argv[1], sys.argv[2]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 30
    kernels, copies = load(path)
    if not kernels:
        sys.exit("no kernel records in the report")
    recs = [(s, e) for s, e, _ in kernels] + [(s, e) for s, e, _, _ in copies]
    lo = min(s for s, _ in recs)
    hi = max(e for _, e in recs)
    k_iv = [(s, e) for s, e, _ in kernels]
    c_iv = [(s, e) for s, e, _, _ in copies]
    span = (hi - lo) / 1e6
    kern = union_ms(k_iv, lo, hi) / 1e6
    copy = union_ms(c_iv, lo, hi) / 1e6
    both = union_ms(k_iv + c_iv, lo, hi) / 1e6
    gap_ns, gap_n = gaps_over(k_iv + c_iv, lo, hi)
    h2d = [(s, e, b) for s, e, b, k in copies if k == COPY_HTOD]
    d2h = [(s, e, b) for s, e, b, k in copies if k == COPY_DTOH]
    cat_ms = collections.Counter()
    cat_n = collections.Counter()
    name_ms = collections.Counter()
    name_n = collections.Counter()
    name_cat = {}
    for s, e, n in kernels:
        c = categorize(n)
        cat_ms[c] += (e - s) / 1e6
        cat_n[c] += 1
        name_ms[n] += (e - s) / 1e6
        name_n[n] += 1
        name_cat[n] = c
    out = {
        "source": path,
        "span_ms": span,
        "kernel_union_ms": kern,
        "copy_union_ms": copy,
        "any_busy_ms": both,
        "idle_ms": span - both,
        "idle_gaps_over_20us": gap_n,
        "idle_gap_ms": gap_ns / 1e6,
        "n_kernels": len(kernels),
        "n_copies": len(copies),
        "h2d_mb": sum(b for _, _, b in h2d) / 1e6,
        "h2d_busy_ms": sum(e - s for s, e, _ in h2d) / 1e6,
        "d2h_mb": sum(b for _, _, b in d2h) / 1e6,
        "d2h_busy_ms": sum(e - s for s, e, _ in d2h) / 1e6,
        "kernel_sum_ms": sum(cat_ms.values()),
        "categories": {c: {"kernel_sum_ms": round(cat_ms[c], 3), "calls": cat_n[c]} for c in cat_ms},
        "top_kernels": [{"name": n[:160], "category": name_cat[n], "sum_ms": round(t, 3), "calls": name_n[n]}
                        for n, t in name_ms.most_common(top)],
    }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"span {span:.1f} ms | kernels union {kern:.1f} ms | copies union {copy:.1f} ms | idle {span - both:.1f} ms "
          f"({gap_n} gaps over 20 us) | H2D {out['h2d_mb']:.1f} MB in {out['h2d_busy_ms']:.1f} ms | "
          f"D2H {out['d2h_mb']:.2f} MB")
    for c, v in sorted(cat_ms.items(), key=lambda x: -x[1]):
        print(f"  {v:9.1f} ms  {cat_n[c]:7d} calls  {c}")


if __name__ == "__main__":
    main()
