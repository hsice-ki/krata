"""Run the quantized fused MoE kernel on Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf.

1. Correctness: on selected layers (including every layer whose experts use a less common quant type),
   compare the kernel with the same MoE math on weights dequantized by the gguf package.
2. Benchmark: for all 40 layers, time 256 decode tokens per layer (1 warm-up pass, median of 3 passes),
   router included, and add the per-layer times up to the MoE cost of one decode token.

The 3050 cannot hold all 40 layers of experts (about 19.5 GB), so layers are loaded one at a time.
Hidden states are synthetic (unit-RMS random): real activations would need the attention layers.

Usage: GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf python test_qwen36_gguf.py
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize
from load_ext import load_ext

GGUF = os.environ["GGUF"]
TOKENS, RUNS, K, N_LAYERS = 256, 3, 8, 40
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


def fused(ext, x, w, ids, wts):
    a = []
    for part in ("gate", "up", "down"):
        a += list(w[f"{part}_exps"])
    for part in ("gate", "up", "down"):
        a += list(w[f"{part}_shexp"])
    return ext.active_moe_q_forward(x, *a, ids, wts, 256, 512)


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
    ext = load_ext("active_moe_q")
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

    per_layer = []
    for L in range(N_LAYERS):
        w = load_layer(T, L, dev)
        def decode_pass():
            for t in range(TOKENS):
                fused(ext, xs[t], w, *route(xs[t], w))
            torch.cuda.synchronize()
        decode_pass()  # warm-up
        runs = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            decode_pass()
            runs.append((time.perf_counter() - t0) / TOKENS * 1e3)
        per_layer.append(sorted(runs)[RUNS // 2])
        del w
        torch.cuda.empty_cache()
    total = sum(per_layer)
    res = {"engine": "fused kernel (MoE block only)", "file": os.path.basename(GGUF),
           "device": torch.cuda.get_device_name(), "tokens": TOKENS, "runs": RUNS,
           "max_rel_err": float(f"{worst:.3g}"),
           "moe_ms_per_layer_mean": round(total / N_LAYERS, 4),
           "moe_ms_per_token_40_layers": round(total, 3),
           "moe_only_tok_s": round(1000 / total, 1),
           "per_layer_ms": [round(v, 4) for v in per_layer]}
    print(json.dumps(res))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
