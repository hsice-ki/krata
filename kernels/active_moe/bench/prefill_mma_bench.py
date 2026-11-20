"""Batched prefill MoE (prefill_mma.cu, INT8 tensor cores) against the per-token kernel, all layers of the model.

1. Real hidden states (CAPTURE, see bench/capture/README.md): for every layer, the batched output for all captured
   prompt tokens against the per-token kernel on the same routes (max rel err), and the first CHECK_TOKENS tokens
   against the gguf dequantizer reference. Also: the batched router's experts against llama.cpp's choices.
2. Timing: PREFILL_TOKENS unit-RMS tokens (the length of the server benchmark prompt) through every layer, the
   batched path and the per-token kernel, one warm-up pass and RUNS passes. A pass is the sum over layers, so
   min and max are over whole passes. Wall clock with a sync at the end (time_ms, events=False), as the existing
   prefill row of test_qwen36_gguf.py.

Usage (from kernels/active_moe, on one GPU):
  GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf CAPTURE=bench/capture PEAK_GB_S=224 OUT=prefill_mma.json \
    python bench/prefill_mma_bench.py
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
from load_ext import load_ext, load_prefill_ext  # noqa: E402
from moe_testlib import ref_moe, spread, time_ms, unit_rms  # noqa: E402
from test_prefill_mma import bank_args, banks, raw_layer, rel_err  # noqa: E402

CAPTURE = os.environ.get("CAPTURE", os.path.join(HERE, "capture"))
PREFILL_TOKENS, RUNS, CHECK_TOKENS = 2397, 7, 8
REL_TOL = 1e-3
DEV = "cuda"
PEAK_GB_S = float(os.environ.get("PEAK_GB_S", "224"))
INT8_PEAK_TOPS = 82.6  # measured mma.sync.m16n8k32.s8 instruction peak on the 3050 (gpu_utilization.md)
OUT = os.environ.get("OUT", "prefill_mma.json")
QUICK = os.environ.get("QUICK") == "1"  # batched timing only: no real-states check, no per-token timing


def captured(name, dtype, cols):
    return np.fromfile(os.path.join(CAPTURE, f"{name}.bin"), dtype=dtype).reshape(-1, cols)


def tile_bytes(layer, E, counts):
    """Weight bytes the batched kernels stage for one layer: every tile of 32 pairs streams its expert's three
    matrices once per row block, so the bytes are sum over experts of ceil(count / 32) times the expert's bytes."""
    routed = sum(t.nbytes for t, _ in layer["routed"]) / E
    shared = sum(t.nbytes for t, _ in layer["shared"])
    tiles_routed = int(((counts[:E] + 31) // 32).sum())
    tiles_shared = int((counts[E] + 31) // 32)
    return tiles_routed * routed + tiles_shared * shared, tiles_routed + tiles_shared


def main():
    if not os.environ.get("GGUF") or not os.path.isdir(CAPTURE):
        sys.exit("set GGUF=/path/to/model.gguf and CAPTURE=/path/to/capture")
    ext_tok, ext_pre = load_ext(), load_prefill_ext()
    path = os.environ["GGUF"]
    reader = GGUFReader(path)
    T, shape = qg.tensors(reader), qg.model_shape(reader)
    n_layers, K, H, I, E = shape["layers"], shape["K"], shape["H"], shape["I"], shape["E"]
    print(f"device: {torch.cuda.get_device_name()}  file: {os.path.basename(path)}  shape: {shape}")

    # 1. real hidden states, per layer
    n_tok = captured("attn_post_norm-0", np.float32, H).shape[0]
    worst, per_layer_err, same_experts, route_pairs = 0.0, [], 0, 0
    for L in range(0 if QUICK else n_layers):
        xs = torch.from_numpy(captured(f"attn_post_norm-{L}", np.float32, H).copy()).to(DEV)
        ref_ids = torch.from_numpy(captured(f"ffn_moe_topk-{L}", np.int32, K).copy()).to(DEV)
        layer = raw_layer(T, L)
        r_pre, s_pre = bank_args(layer, shape)
        r_tok, s_tok = banks(ext_tok, layer, shape)
        y, ids32, wts = ext_pre.prefill(xs, r_pre, s_pre, layer["router"], layer["shgate"], K)
        torch.cuda.synchronize()
        for t in range(n_tok):
            same_experts += int(set(ids32[t].tolist()) == set(ref_ids[t].tolist()))
            route_pairs += 1
        y_tok = torch.stack([ext_tok.forward(xs[t], r_tok, s_tok, ids32[t].contiguous(), wts[t].contiguous())
                             for t in range(n_tok)])
        err_tok = rel_err(y, y_tok)
        err_ref = 0.0
        for t in range(CHECK_TOKENS):
            ref = ref_moe(xs[t], wts[t], qg.slot_weights(T, L, ids32[t].tolist()), torch.float32)
            err_ref = max(err_ref, rel_err(y[t], ref))
        per_layer_err.append({"vs_per_token": float(f"{err_tok:.3g}"), "vs_gguf": float(f"{err_ref:.3g}")})
        worst = max(worst, err_tok, err_ref)
        print(f"  layer {L:2d}: vs per-token {err_tok:.2e}, vs gguf ({CHECK_TOKENS} tokens) {err_ref:.2e}", flush=True)
        del layer, r_tok, s_tok
        torch.cuda.empty_cache()
    if worst >= REL_TOL or same_experts != route_pairs:
        print(f"FAIL: worst rel err {worst:.2e}, routes {same_experts}/{route_pairs}")
        return 1

    # 2. timing over all layers, synthetic prefill tokens
    xp = unit_rms(PREFILL_TOKENS, H, DEV)
    per = {"prefill_batched": [], "prefill_per_token": []}
    bytes_staged, tiles_total, act_bytes = 0, 0, 0
    weight_bytes_fixed = 0
    for L in range(n_layers):
        layer = raw_layer(T, L)
        r_pre, s_pre = bank_args(layer, shape)
        r_tok, s_tok = banks(ext_tok, layer, shape)
        _, ids32, _ = ext_pre.prefill(xp, r_pre, s_pre, layer["router"], layer["shgate"], K)
        # counts per expert over the routed pairs and the shared expert (one pair per token, id E)
        counts = torch.bincount(torch.cat([ids32.reshape(-1).long(), torch.full((PREFILL_TOKENS,), E, device=DEV)]),
                                minlength=E + 1)
        b, tl = tile_bytes(layer, E, counts.cpu())
        bytes_staged += b
        tiles_total += tl
        weight_bytes_fixed += sum(t.nbytes for t, _ in layer["routed"]) + sum(t.nbytes for t, _ in layer["shared"])
        P = PREFILL_TOKENS * (K + 1)
        # out written and read by the sum (fp32), act written and read (fp32), quantized act (2 x int8 + float4/16)
        act_bytes += P * H * 4 * 2 + P * I * 4 * 2 + P * I * 2 * 2 + P * (I // 16) * 16 * 2
        per["prefill_batched"].append(time_ms(partial(ext_pre.prefill, xp, r_pre, s_pre, layer["router"],
                                                      layer["shgate"], K), runs=RUNS, events=False, per_call=1))
        if not QUICK:
            per["prefill_per_token"].append(time_ms(partial(qg.run_tokens_kernel, ext_tok,
                                                            _Layer(r_tok, s_tok, layer, K), xp),
                                                    runs=RUNS, events=False, per_call=PREFILL_TOKENS))
        print(f"  layer {L:2d} timed: batched {spread(per['prefill_batched'][-1])['median']:.3f} ms", flush=True)
        del layer, r_tok, s_tok
        torch.cuda.empty_cache()

    if QUICK:
        pass_ms = [sum(per["prefill_batched"][L][r] for L in range(n_layers)) for r in range(RUNS)]
        print(f"QUICK batched pass ms: median {spread(pass_ms)['median']:.2f} min {min(pass_ms):.2f} max {max(pass_ms):.2f} "
              f"tok/s {PREFILL_TOKENS * 1000 / spread(pass_ms)['median']:.1f}", flush=True)
        return 0

    def totals(key):
        # per-token values are ms per token (time_ms divides by per_call): scale to ms per pass
        scale = PREFILL_TOKENS if key == "prefill_per_token" else 1
        return [scale * sum(per[key][L][r] for L in range(n_layers)) for r in range(RUNS)]

    ops_useful = 2 * PREFILL_TOKENS * (K + 1) * 3 * I * H * n_layers  # 2 per multiply-add over the pairs
    imma_ops = 2 * ops_useful  # two int8 terms per activation value
    res = {"file": os.path.basename(path), "device": torch.cuda.get_device_name(), "prompt_tokens": PREFILL_TOKENS,
           "layers": n_layers, "runs": RUNS, "warmup": 1, "shape": shape,
           "statistic": "median over runs; min and max over runs (whole passes over all layers)",
           "real_states": {"tokens_per_layer": n_tok, "max_rel_err": float(f"{worst:.3g}"),
                           "routes_same_experts_as_llama_cpp": [same_experts, route_pairs],
                           "per_layer": per_layer_err},
           "per_pass_ms": {k: spread(totals(k)) for k in per},
           "tok_s": {k: {"median": 0, "min": 0, "max": 0} for k in per}}
    for k in per:
        s = spread(totals(k))
        res["tok_s"][k] = {"median": PREFILL_TOKENS * 1000 / s["median"], "min": PREFILL_TOKENS * 1000 / s["max"],
                           "max": PREFILL_TOKENS * 1000 / s["min"]}
    bt = [bytes_staged / (ms / 1e3) / 1e9 for ms in totals("prefill_batched")]
    tt = [ops_useful / (ms / 1e3) / 1e12 for ms in totals("prefill_batched")]
    it = [imma_ops / (ms / 1e3) / 1e12 for ms in totals("prefill_batched")]
    res["batched_efficiency"] = {
        "weight_bytes_staged_per_pass": bytes_staged, "tiles_per_pass": tiles_total,
        "weight_bytes_all_experts_once": weight_bytes_fixed, "activation_bytes_est_per_pass": act_bytes,
        "useful_tops": spread(tt), "imma_tops_executed": spread(it),
        "pct_int8_tensor_peak": {k: round(100 * v / INT8_PEAK_TOPS, 2) for k, v in spread(it).items() if k != "runs"},
        "weight_gb_s": spread(bt),
        "pct_mem_peak_weights": {k: round(100 * v / PEAK_GB_S, 2) for k, v in spread(bt).items() if k != "runs"},
        "pct_mem_peak_weights_and_act": {
            k: round(100 * ((bytes_staged + act_bytes) / (spread(totals("prefill_batched"))[k] / 1e3)) / 1e9 / PEAK_GB_S, 2)
            for k in ("median", "min", "max")},
    }
    print(json.dumps(res["tok_s"], indent=1))
    print(json.dumps(res["batched_efficiency"], indent=1))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")
    return 0


class _Layer:
    """What test_qwen36_gguf.run_tokens_kernel reads: routed, shared, router, shared_gate and K."""

    def __init__(self, routed, shared, layer, K):
        self.routed, self.shared, self.K = routed, shared, K
        self.router, self.shared_gate = layer["router"], layer["shgate"]


if __name__ == "__main__":
    sys.exit(main())
