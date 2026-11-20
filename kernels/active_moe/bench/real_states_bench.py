"""Correctness and decode timing of the GGUF fused MoE kernel on real MoE-block inputs.

The inputs come from bench/capture/ (llama.cpp eval callback on a real prompt, see bench/capture/README.md):
for every layer, attn_post_norm-<L>.bin is the MoE block input of each prompt token, and ffn_moe_topk-<L>.bin
is the expert ids llama.cpp's router chose for it. Instead of synthetic unit-RMS vectors, the kernel gets
these vectors, so the routes are the ones a real token produces.

1. Routing: our router (softmax, top-8, the same as test_qwen36_gguf.py) on the captured inputs, compared with
   the expert ids llama.cpp chose for the same tokens.
2. Correctness: on each layer, the first CHECK_TOKENS tokens, against the same MoE math on weights dequantized
   by the gguf package (the reference from test_qwen36_gguf.py).
3. Decode timing: for all 40 layers, TOKENS real tokens per layer, one warm-up pass and the median of 3 passes,
   router included; and the kernel alone with routes computed beforehand (CUDA events). Bandwidth and percent of
   peak are computed the same way as in test_qwen36_gguf.py.

Usage (run from kernels/active_moe, on one GPU):
  GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf CAPTURE=/path/to/capture PEAK_GB_S=224 OUT=real_states.json \
    python bench/real_states_bench.py
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gguf import GGUFReader
from load_ext import load_ext
from test_qwen36_gguf import tensors, load_layer, route, fused, reference, K

CAPTURE = os.environ["CAPTURE"]
TOKENS, CHECK_TOKENS, RUNS, N_LAYERS, D = 256, 8, 3, 40, 2048
PEAK = float(os.environ.get("PEAK_GB_S", "224"))
OUT = os.environ.get("OUT", "real_states.json")


def captured(name, dtype, cols):
    a = np.fromfile(os.path.join(CAPTURE, f"{name}.bin"), dtype=dtype)
    return a.reshape(-1, cols)


def main():
    dev = "cuda"
    ext = load_ext("active_moe_q")
    GGUF = os.environ["GGUF"]
    T = tensors(GGUFReader(GGUF))
    types = {L: {p: T[f"blk.{L}.ffn_{p}_exps.weight"].tensor_type.name for p in ("gate", "up", "down")}
             for L in range(N_LAYERS)}
    print(f"device: {torch.cuda.get_device_name()}  file: {os.path.basename(GGUF)}  capture: {CAPTURE}")

    xs_all, ids_all = {}, {}
    for L in range(N_LAYERS):
        xs_all[L] = torch.from_numpy(captured(f"attn_post_norm-{L}", np.float32, D).copy()).to(dev)
        ids_all[L] = captured(f"ffn_moe_topk-{L}", np.int32, K)
    n_tok = xs_all[0].shape[0]
    assert all(xs_all[L].shape[0] == n_tok for L in range(N_LAYERS)), "token counts differ between layers"
    assert n_tok >= TOKENS, f"capture has {n_tok} tokens, need {TOKENS}"

    # 1. routing check and 2. correctness, per layer
    match_tokens, match_all = 0, 0
    worst, per_layer_err = 0.0, []
    for L in range(N_LAYERS):
        w = load_layer(T, L, dev)
        xs = xs_all[L]
        for t in range(n_tok):
            ids, _ = route(xs[t], w)
            same = set(ids.tolist()) == set(ids_all[L][t].tolist())
            match_tokens += int(same)
            match_all += 1
        err = 0.0
        for t in range(CHECK_TOKENS):
            ids, wts = route(xs[t], w)
            y = fused(ext, xs[t], w, ids, wts)
            ref = reference(T, L, xs[t], ids, wts, dev)
            err = max(err, ((y - ref).abs().max() / ref.abs().max()).item())
        per_layer_err.append(err)
        worst = max(worst, err)
        del w
        print(f"  layer {L:2d}: max rel err {err:.2e}")
    assert worst < 1e-3, f"quantized kernel mismatch on real inputs: {worst:.2e}"
    routing = {"tokens_checked": match_all, "same_expert_set": match_tokens,
               "fraction": round(match_tokens / match_all, 4)}
    print(f"routing: {match_tokens}/{match_all} token-layer pairs pick the same 8 experts as llama.cpp")

    # 3. decode timing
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

    dec, kern, kbytes, rbytes = [], [], [], []
    for L in range(N_LAYERS):
        w = load_layer(T, L, dev)
        kb = sum(w[f"{p}_exps"][0].numel() * K // 256 + w[f"{p}_shexp"][0].numel() for p in ("gate", "up", "down"))
        rb = (w["router"].numel() + w["shgate"].numel()) * 4
        kbytes.append(kb); rbytes.append(rb)
        xs = xs_all[L][:TOKENS]

        def run_tokens(x):
            for t in range(x.shape[0]):
                fused(ext, x[t], w, *route(x[t], w))
        dec.append(median_ms(lambda: run_tokens(xs), TOKENS))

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
        print(f"  layer {L:2d}: decode {dec[-1]:.4f} ms/token, kernel only {kern[-1]:.4f} ms/token")

    def summary(per_layer_ms, bytes_per_layer):
        total = sum(per_layer_ms)
        gbs = sum(bytes_per_layer) / total / 1e6
        return {"ms_per_token_40_layers": round(total, 3), "tok_s": round(1000 / total, 1),
                "gb_s": round(gbs, 1), "pct_of_peak": round(100 * gbs / PEAK, 1)}

    with_router = [k + r for k, r in zip(kbytes, rbytes)]
    res = {"engine": "fused kernel (MoE block only), real hidden states", "file": os.path.basename(GGUF),
           "device": torch.cuda.get_device_name(), "peak_gb_s": PEAK, "runs": RUNS,
           "input": {"source": "llama.cpp 9d25e0014 eval callback, CPU backend, one prompt (bench/capture/prompt.txt)",
                     "prompt_tokens": n_tok, "layers": N_LAYERS, "tokens_timed_per_layer": TOKENS},
           "max_rel_err": float(f"{worst:.3g}"),
           "max_rel_err_per_layer": [float(f"{e:.3g}") for e in per_layer_err],
           "routing_vs_llama_cpp": routing,
           "bytes_per_token_40_layers": {"kernel": sum(kbytes), "router": sum(rbytes)},
           "decode": {"tokens": TOKENS, **summary(dec, with_router)},
           "kernel_only": {"tokens": TOKENS, **summary(kern, kbytes)},
           "per_layer_ms": {"decode": [round(v, 4) for v in dec], "kernel_only": [round(v, 4) for v in kern]}}
    print(json.dumps({k: v for k, v in res.items() if k != "per_layer_ms"}))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
