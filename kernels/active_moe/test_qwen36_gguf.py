"""Run the quantized fused MoE kernel on Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf.

1. Correctness: on selected layers (including every layer whose experts use a less common quant type),
   compare the kernel with the same MoE math on weights dequantized by the gguf package.
2. Benchmark, for all 40 layers, with one warm-up pass and the median of 3 passes:
   - decode: 256 tokens per layer, router included;
   - prefill: a 2,397-token prompt (the length the server benchmark sent), layer by layer. The kernel
     handles one token per call, so prefill is the same call repeated for every prompt token;
   - kernel only: the 256 decode tokens again with the routes computed beforehand, timed with CUDA
     events, to separate the kernel's own time from the torch router.
   Per-layer times are added up to the MoE cost of one token. Bandwidth is the weight bytes each call
   reads (8 routed experts, the shared expert, and the router weights when the router is timed) divided
   by the time, and is reported as a percentage of the GPU's theoretical peak (bw_peak.py).

The 3050 cannot hold all 40 layers of experts (about 19.5 GB), so layers are loaded one at a time.
Hidden states are synthetic (unit-RMS random): real activations would need the attention layers.

Usage: GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 python test_qwen36_gguf.py
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize
from load_ext import load_ext

GGUF = os.environ["GGUF"]
TOKENS, PREFILL_TOKENS, RUNS, K, N_LAYERS = 256, 2397, 3, 8, 40
H, I = 2048, 512  # hidden size and expert width of Qwen3.6-35B-A3B
PEAK = float(os.environ.get("PEAK_GB_S", "224"))
OUT = os.environ.get("OUT", "kernel_q4.json")


def tensors(reader):
    return {t.name: t for t in reader.tensors}


def load_layer(T, L, dev):
    w = {}
    for part in ("gate", "up", "down"):
        for kind in ("exps", "shexp"):
            t = T[f"blk.{L}.ffn_{part}_{kind}.weight"]
            w[f"{part}_{kind}"] = (torch.from_numpy(np.ascontiguousarray(t.data)).reshape(-1).to(dev),
                                   int(t.tensor_type))
    w["router"] = torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp.weight"].data, dtype=np.float32)).to(dev)
    w["shgate"] = torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp_shexp.weight"].data, dtype=np.float32)).to(dev)
    return w


def route(x, w):
    probs = F.softmax(w["router"] @ x, dim=-1)
    top, idx = torch.topk(probs, K)
    sg = torch.sigmoid(w["shgate"] @ x).reshape(1)
    return idx.to(torch.int32), torch.cat([top / top.sum(), sg]).contiguous()


def make_banks(ext, w):
    """(gate, up, down) Banks for routed and shared experts, built once per layer."""
    def bank(name, rows, cols):
        t, typ = w[name]
        return ext.Bank(t, typ, rows, cols)
    routed = (bank("gate_exps", I, H), bank("up_exps", I, H), bank("down_exps", H, I))
    shared = (bank("gate_shexp", I, H), bank("up_shexp", I, H), bank("down_shexp", H, I))
    return routed, shared


def fused(ext, x, w, ids, wts):
    return ext.forward(x, w["routed"], w["shared"], ids, wts)


def reference(T, L, x, ids, wts, dev):
    """Same math on gguf-dequantized fp32 weights."""
    def deq(name, e=None):
        t = T[f"blk.{L}.{name}.weight"]
        raw = t.data if e is None else t.data[e]
        return torch.from_numpy(dequantize(np.asarray(raw), t.tensor_type).astype(np.float32)).to(dev)
    y = torch.zeros_like(x)
    for s, e in enumerate(ids.tolist()):
        a = F.silu(deq("ffn_gate_exps", e) @ x) * (deq("ffn_up_exps", e) @ x)
        y += wts[s] * (deq("ffn_down_exps", e) @ a)
    a = F.silu(deq("ffn_gate_shexp") @ x) * (deq("ffn_up_shexp") @ x)
    return y + wts[K] * (deq("ffn_down_shexp") @ a)


def main():
    dev = "cuda"
    ext = load_ext()
    T = tensors(GGUFReader(GGUF))
    torch.manual_seed(0)
    xs = torch.randn(TOKENS, 2048, device=dev)
    xs = xs / xs.pow(2).mean(-1, keepdim=True).sqrt()

    types = {L: {p: T[f"blk.{L}.ffn_{p}_exps.weight"].tensor_type.name for p in ("gate", "up", "down")}
             for L in range(N_LAYERS)}
    check = sorted({0, 20, 39} | {L for L, t in types.items() if t != {"gate": "Q4_K", "up": "Q4_K", "down": "Q5_K"}})
    print(f"device: {torch.cuda.get_device_name()}  file: {os.path.basename(GGUF)}")
    print(f"correctness layers: {check}")

    worst = 0.0
    for L in check:
        w = load_layer(T, L, dev)
        w["routed"], w["shared"] = make_banks(ext, w)
        err = 0.0
        for t in range(8):
            ids, wts = route(xs[t], w)
            y = fused(ext, xs[t], w, ids, wts)
            ref = reference(T, L, xs[t], ids, wts, dev)
            err = max(err, ((y - ref).abs().max() / ref.abs().max()).item())
        worst = max(worst, err)
        print(f"  layer {L:2d} {types[L]}: max rel err {err:.2e}")
        del w
    assert worst < 1e-3, f"quantized kernel mismatch: {worst:.2e}"

    xp = torch.randn(PREFILL_TOKENS, 2048, device=dev)
    xp = xp / xp.pow(2).mean(-1, keepdim=True).sqrt()

    def median_ms(fn, n_tokens):
        fn()  # warm-up
        torch.cuda.synchronize()
        runs = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            runs.append((time.perf_counter() - t0) / n_tokens * 1e3)
        return sorted(runs)[RUNS // 2]

    dec, pre, kern, kbytes, rbytes = [], [], [], [], []
    for L in range(N_LAYERS):
        w = load_layer(T, L, dev)
        w["routed"], w["shared"] = make_banks(ext, w)
        # weight bytes one call reads: 8 routed experts plus the whole shared expert
        kb = sum(w[f"{p}_exps"][0].numel() * K // 256 + w[f"{p}_shexp"][0].numel() for p in ("gate", "up", "down"))
        rb = (w["router"].numel() + w["shgate"].numel()) * 4  # fp32 router weights
        kbytes.append(kb); rbytes.append(rb)

        def run_tokens(x):
            for t in range(x.shape[0]):
                fused(ext, x[t], w, *route(x[t], w))
        dec.append(median_ms(lambda: run_tokens(xs), TOKENS))
        pre.append(median_ms(lambda: run_tokens(xp), PREFILL_TOKENS))

        routes = [route(xs[t], w) for t in range(TOKENS)]
        def kernel_only():
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for t in range(TOKENS):
                fused(ext, xs[t], w, *routes[t])
            b.record(); b.synchronize()
            return a.elapsed_time(b) / TOKENS
        kernel_only()  # warm-up
        kern.append(sorted(kernel_only() for _ in range(RUNS))[RUNS // 2])
        del w, routes
        torch.cuda.empty_cache()

    def summary(per_layer_ms, bytes_per_layer):
        total = sum(per_layer_ms)
        gbs = sum(bytes_per_layer) / total / 1e6
        return {"ms_per_token_40_layers": round(total, 3), "tok_s": round(1000 / total, 1),
                "gb_s": round(gbs, 1), "pct_of_peak": round(100 * gbs / PEAK, 1)}

    with_router = [k + r for k, r in zip(kbytes, rbytes)]
    res = {"engine": "fused kernel (MoE block only)", "file": os.path.basename(GGUF),
           "device": torch.cuda.get_device_name(), "peak_gb_s": PEAK, "runs": RUNS,
           "max_rel_err": float(f"{worst:.3g}"),
           "bytes_per_token_40_layers": {"kernel": sum(kbytes), "router": sum(rbytes)},
           "decode": {"tokens": TOKENS, **summary(dec, with_router)},
           "prefill": {"prompt_tokens": PREFILL_TOKENS, **summary(pre, with_router)},
           "kernel_only": {"tokens": TOKENS, **summary(kern, kbytes)},
           "per_layer_ms": {"decode": [round(v, 4) for v in dec], "prefill": [round(v, 4) for v in pre],
                            "kernel_only": [round(v, 4) for v in kern]}}
    print(json.dumps(res))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
