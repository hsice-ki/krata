"""Correctness and timing of the GGUF fused MoE kernel on real MoE-block inputs.

The inputs come from bench/capture/ (llama.cpp eval callback on a real prompt, see bench/capture/README.md):
for every layer, attn_post_norm-<L>.bin is the MoE block input of each prompt token, and ffn_moe_topk-<L>.bin
is the expert ids llama.cpp's router chose for it. Instead of synthetic unit-RMS vectors, the kernel gets
these vectors, so the routes are the ones a real token produces.

1. Routing: our router (softmax, top-K, the same as test_qwen36_gguf.py) and the router inside the kernel
   (forward_router) on the captured inputs, compared with the expert ids llama.cpp chose for the same tokens.
2. Correctness: on each layer, the first CHECK_TOKENS tokens, against the same MoE math on weights dequantized
   by the gguf package (the reference from test_qwen36_gguf.py).
3. Timing: for all layers, TOKENS real tokens per layer, one warm-up pass and then RUNS passes, median, min and
   max. Decode is wall clock with the router inside the kernel; decode, host router is wall clock with the torch
   router on the host; kernel-only uses the routes computed beforehand and CUDA events. Bandwidth and percent of peak are computed the same way as in test_qwen36_gguf.py.

Usage (run from kernels/active_moe, on one GPU):
  GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf CAPTURE=/path/to/capture PEAK_GB_S=224 OUT=real_states.json \
    python bench/real_states_bench.py
"""
import json
import os
import sys
from functools import partial

import numpy as np
import torch
from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import test_qwen36_gguf as qg  # noqa: E402
from load_ext import load_ext  # noqa: E402
from moe_testlib import ref_moe, route, spread, time_ms  # noqa: E402

CAPTURE = os.environ.get("CAPTURE", "")
TOKENS, CHECK_TOKENS, RUNS = 256, 8, 7
REL_TOL = 1e-3
DEV = "cuda"
PEAK = float(os.environ.get("PEAK_GB_S", "224"))
OUT = os.environ.get("OUT", "real_states.json")


def captured(name, dtype, cols):
    a = np.fromfile(os.path.join(CAPTURE, f"{name}.bin"), dtype=dtype)
    return a.reshape(-1, cols)


def main():
    if not CAPTURE or not os.environ.get("GGUF"):
        sys.exit("set CAPTURE=/path/to/capture and GGUF=/path/to/model.gguf")
    ext = load_ext()
    path = os.environ["GGUF"]
    reader = GGUFReader(path)
    T, shape = qg.tensors(reader), qg.model_shape(reader)
    n_layers, K, H = shape["layers"], shape["K"], shape["H"]
    print(f"device: {torch.cuda.get_device_name()}  file: {os.path.basename(path)}  capture: {CAPTURE}")

    xs_all, ids_all = {}, {}
    for L in range(n_layers):
        xs_all[L] = torch.from_numpy(captured(f"attn_post_norm-{L}", np.float32, H).copy()).to(DEV)
        ids_all[L] = captured(f"ffn_moe_topk-{L}", np.int32, K)
    n_tok = xs_all[0].shape[0]
    assert all(xs_all[L].shape[0] == n_tok for L in range(n_layers)), "token counts differ between layers"
    assert n_tok >= TOKENS, f"capture has {n_tok} tokens, need {TOKENS}"

    # 1. routing and 2. correctness, per layer
    match_tokens, match_all, kernel_match, kernel_vs_torch = 0, 0, 0, 0
    worst, per_layer_err = 0.0, []
    for L in range(n_layers):
        layer = qg.build_layer(ext, T, L, shape)
        xs = xs_all[L]
        for t in range(n_tok):
            ids, _ = route(xs[t], layer.router, layer.shared_gate, K)
            kids = ext.forward_router(xs[t], layer.routed, layer.shared, layer.router, layer.shared_gate, K)[1]
            ref_set = set(ids_all[L][t].tolist())
            match_tokens += int(set(ids.tolist()) == ref_set)
            kernel_match += int(set(kids.tolist()) == ref_set)
            kernel_vs_torch += int(torch.equal(kids, ids))
            match_all += 1
        err = 0.0
        for t in range(CHECK_TOKENS):
            ids, wts = route(xs[t], layer.router, layer.shared_gate, K)
            y = ext.forward(xs[t], layer.routed, layer.shared, ids, wts)
            ref = ref_moe(xs[t], wts, qg.slot_weights(T, L, ids.tolist()), torch.float32)
            err = max(err, ((y - ref).abs().max() / ref.abs().max()).item())
        per_layer_err.append(err)
        worst = max(worst, err)
        print(f"  layer {L:2d}: max rel err {err:.2e}")
        del layer
    routing = {"tokens_checked": match_all, "same_expert_set": match_tokens,
               "fraction": round(match_tokens / match_all, 4),
               "kernel_router_same_expert_set": kernel_match,
               "kernel_router_ids_equal_torch_route": kernel_vs_torch}
    print(f"routing: {match_tokens}/{match_all} token-layer pairs pick the same {K} experts as llama.cpp (torch router)")
    print(f"routing, router in kernel: {kernel_match}/{match_all} same set as llama.cpp, "
          f"{kernel_vs_torch}/{match_all} ids equal to torch.route in order")
    if kernel_match != match_all or kernel_vs_torch != match_all:
        print("FAIL: router in kernel differs")
        return 1
    if worst >= REL_TOL:
        print(f"FAIL: quantized kernel mismatch on real inputs: {worst:.2e}")
        return 1

    # 3. timing
    per = {"decode": [], "decode_host_router": [], "kernel": []}
    kbytes, rbytes = [], []
    for L in range(n_layers):
        layer = qg.build_layer(ext, T, L, shape)
        kbytes.append(layer.kernel_bytes)
        rbytes.append(layer.router_bytes)
        xs = xs_all[L][:TOKENS]
        per["decode"].append(time_ms(partial(qg.run_tokens_kernel, ext, layer, xs), runs=RUNS, events=False,
                                     per_call=TOKENS))
        per["decode_host_router"].append(time_ms(partial(qg.run_tokens, ext, layer, xs), runs=RUNS, events=False,
                                                 per_call=TOKENS))
        routes = [route(xs[t], layer.router, layer.shared_gate, K) for t in range(TOKENS)]
        per["kernel"].append(time_ms(partial(qg.run_kernel, ext, layer, xs, routes), runs=RUNS, events=True,
                                     per_call=TOKENS))
        print(f"  layer {L:2d}: decode {spread(per['decode'][-1])['median']:.4f} ms/token, "
              f"host router {spread(per['decode_host_router'][-1])['median']:.4f} ms/token, "
              f"kernel only {spread(per['kernel'][-1])['median']:.4f} ms/token", flush=True)
        del layer, routes
        torch.cuda.empty_cache()

    def totals(key):
        return [sum(per[key][L][r] for L in range(n_layers)) for r in range(RUNS)]

    kb, rb = sum(kbytes), sum(rbytes)
    res = {"engine": "fused kernel (MoE block only), real hidden states", "file": os.path.basename(path),
           "device": torch.cuda.get_device_name(), "peak_gb_s": PEAK, "runs": RUNS, "warmup": 1,
           "statistic": "median over runs; min and max over runs (whole passes over all layers)",
           "input": {"source": "llama.cpp 9d25e0014 eval callback, CPU backend, one prompt (bench/capture/prompt.txt)",
                     "prompt_tokens": n_tok, "layers": n_layers, "tokens_timed_per_layer": TOKENS},
           "max_rel_err": float(f"{worst:.3g}"),
           "max_rel_err_per_layer": [float(f"{e:.3g}") for e in per_layer_err],
           "routing_vs_llama_cpp": routing,
           "bytes_per_token_40_layers": {"kernel": kb, "router": rb},
           "decode": {"tokens": TOKENS, **qg.describe(totals("decode"), kb + rb, PEAK)},
           "decode_host_router": {"tokens": TOKENS, **qg.describe(totals("decode_host_router"), kb + rb, PEAK)},
           "kernel_only": {"tokens": TOKENS, **qg.describe(totals("kernel"), kb, PEAK)},
           "per_layer_ms": {k: [round(spread(v)["median"], 4) for v in per[k]] for k in per}}
    print(f"decode {res['decode']['tok_s']} tok/s, kernel only {res['kernel_only']['tok_s']} tok/s")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
