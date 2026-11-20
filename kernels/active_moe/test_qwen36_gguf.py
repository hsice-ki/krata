"""Run the quantized fused MoE kernel on a Qwen3.6-35B-A3B GGUF file.

1. Correctness (pytest test): on selected layers, compare the kernel with the same MoE math on weights
   dequantized by the gguf package. The layers are the first, the middle and the last, plus every layer
   whose gate/up/down quant types differ from the first layer's. The router inside the kernel must pick the
   same experts as the torch router (moe_testlib.route), in the same order, on the same tokens.
   A CUDA graph of the decode loop must give the same output as eager calls.
2. Benchmark (main): for all layers, one warm-up pass and then 7 runs, reporting median, min and max:
   - decode: 256 tokens per layer, router inside the kernel, wall clock;
   - decode, graph: the same 256 calls captured in one CUDA graph per layer and replayed, CUDA events;
   - decode, host router: the torch router on the host for every token, then the kernel (the path before #6),
     wall clock;
   - prefill: a 2,397-token prompt (the length the server benchmark sent), layer by layer. The kernel
     handles one token per call, so prefill is the same call repeated for every prompt token;
   - kernel only: the 256 decode tokens again with the routes computed beforehand, timed with CUDA
     events, to separate the kernel's own time from the router.
   A run's total is the sum over the layers of that run's per-layer time, so min and max are over whole
   forward passes. Bandwidth is the bytes each call reads (from the nbytes of the tensors it reads: 8 routed
   experts and the whole shared expert, plus the router weights when the router is timed), as a percentage
   of the GPU's theoretical peak (bench/bw_peak.py).

Shapes come from the GGUF metadata (qwen35moe.*), not from constants. The 3050 cannot hold all layers of
experts (about 19.5 GB), so layers are loaded one at a time. Hidden states are synthetic (unit-RMS random):
real activations would need the attention layers.

pytest test_qwen36_gguf.py   (needs GGUF=/path/to/file.gguf and CUDA)
GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 python test_qwen36_gguf.py   (benchmark, writes kernel_q4.json)
"""
import json
import os
import sys
from functools import partial

import numpy as np
import pytest
import torch
from gguf import GGUFReader
from gguf.quants import dequantize

from moe_testlib import Layer, expert_bytes, ref_moe, route, spread, time_ms, unit_rms

REL_TOL = 1e-3
TOKENS, PREFILL_TOKENS, RUNS = 256, 2397, 7
DEV = "cuda"
PARTS = ("gate", "up", "down")


def gguf_field(reader, key, default=None):
    if key not in reader.fields:
        return default
    f = reader.fields[key]
    return int(f.parts[f.data[0]][0])


def model_shape(reader):
    """H, I, E, K and the number of decoder layers, from the qwen35moe.* metadata. Multi-token-prediction
    layers (nextn_predict_layers) come after the decoder layers and are not benchmarked."""
    arch = bytes(reader.fields["general.architecture"].parts[reader.fields["general.architecture"].data[0]])
    p = arch.decode("utf-8")
    return {"H": gguf_field(reader, f"{p}.embedding_length"),
            "I": gguf_field(reader, f"{p}.expert_feed_forward_length"),
            "E": gguf_field(reader, f"{p}.expert_count"),
            "K": gguf_field(reader, f"{p}.expert_used_count"),
            "layers": gguf_field(reader, f"{p}.block_count") - gguf_field(reader, f"{p}.nextn_predict_layers", 0)}


def tensors(reader):
    return {t.name: t for t in reader.tensors}


def layer_types(T, L):
    return tuple(T[f"blk.{L}.ffn_{p}_exps.weight"].tensor_type.name for p in PARTS)


def correctness_layers(T, n_layers):
    """First, middle and last layer, plus every layer whose quant types differ from the first layer's."""
    base = layer_types(T, 0)
    picked = {0, n_layers // 2, n_layers - 1}
    picked |= {L for L in range(n_layers) if layer_types(T, L) != base}
    return sorted(picked)


def build_layer(ext, T, L, shape):
    """Layer for block L: Banks over the raw quantized tensors, the fp32 router and shared-expert gate."""
    H, I, E, K = shape["H"], shape["I"], shape["E"], shape["K"]

    def raw(name):
        return torch.from_numpy(np.ascontiguousarray(T[name].data)).reshape(-1).to(DEV)

    def typ(name):
        return int(T[name].tensor_type)

    rn = [f"blk.{L}.ffn_{p}_exps.weight" for p in PARTS]
    sn = [f"blk.{L}.ffn_{p}_shexp.weight" for p in PARTS]
    rt, st = [raw(n) for n in rn], [raw(n) for n in sn]
    dims = [(I, H), (I, H), (H, I)]  # (rows, cols) of gate, up, down
    routed = tuple(ext.Bank(t, typ(n), r, c) for t, n, (r, c) in zip(rt, rn, dims))
    shared = tuple(ext.Bank(t, typ(n), r, c) for t, n, (r, c) in zip(st, sn, dims))
    router = torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp.weight"].data, dtype=np.float32)).to(DEV)
    shgate = torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp_shexp.weight"].data, dtype=np.float32)).to(DEV)
    return Layer(H=H, I=I, E=E, K=K, routed=routed, shared=shared,
                 kernel_bytes=expert_bytes(rt, st, E, K),
                 router=router, shared_gate=shgate, router_bytes=router.nbytes + shgate.nbytes)


def slot_weights(T, L, ids):
    """Reference weights for ref_moe: dequantized by the gguf package, routed slots first, shared last."""
    def deq(name, e=None):
        t = T[name]
        raw = t.data if e is None else t.data[e]
        return torch.from_numpy(dequantize(np.asarray(raw), t.tensor_type).astype(np.float32)).to(DEV)

    def weights(s):
        if s < len(ids):
            return tuple(deq(f"blk.{L}.ffn_{p}_exps.weight", ids[s]) for p in PARTS)
        return tuple(deq(f"blk.{L}.ffn_{p}_shexp.weight") for p in PARTS)
    return weights


def check_layers(ext, T, shape, layers):
    """Relative error of the kernel against the gguf reference on 8 tokens per layer. Returns (worst, per-layer)."""
    xs = unit_rms(8, shape["H"], DEV)
    worst, per = 0.0, {}
    for L in layers:
        layer = build_layer(ext, T, L, shape)
        err = 0.0
        for t in range(8):
            ids, wts = route(xs[t], layer.router, layer.shared_gate, layer.K)
            y = ext.forward(xs[t], layer.routed, layer.shared, ids, wts)
            ref = ref_moe(xs[t], wts, slot_weights(T, L, ids.tolist()), torch.float32)
            err = max(err, ((y - ref).abs().max() / ref.abs().max()).item())
        per[L] = err
        worst = max(worst, err)
        del layer
    return worst, per


def run_tokens(ext, layer, x):
    """One kernel call per token, with the torch router on the host (the path before the router moved into the kernel)."""
    for t in range(x.shape[0]):
        ext.forward(x[t], layer.routed, layer.shared, *route(x[t], layer.router, layer.shared_gate, layer.K))


def run_tokens_kernel(ext, layer, x):
    """One kernel call per token, router inside the kernel: no host work between calls."""
    for t in range(x.shape[0]):
        ext.forward_router(x[t], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)


def capture_tokens(ext, layer, x):
    """The run_tokens_kernel loop captured as one CUDA graph. Returns (graph, output of the last token in the capture).
    The eager warm-up runs first, so the grid size and the smem attribute are set outside the capture."""
    run_tokens_kernel(ext, layer, x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for t in range(x.shape[0]):
            y = ext.forward_router(x[t], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)[0]
    return g, y


def graph_error(ext, layer, x):
    """Max abs difference between a replayed graph and eager calls, for the last token of x. Exact is expected:
    the kernel has no atomics on the output path, so the same inputs give the same bits."""
    g, last = capture_tokens(ext, layer, x)
    g.replay()
    torch.cuda.synchronize()
    eager = ext.forward_router(x[-1], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)[0]
    return (last - eager).abs().max().item()


def check_router(ext, T, shape, layers, tokens=8):
    """Kernel router against torch.route on `tokens` tokens per layer: the ids must match in order, and y must match
    the gguf reference for those ids. Returns (worst relative error, token-layer pairs whose ids differ, pairs)."""
    xs = unit_rms(tokens, shape["H"], DEV)
    worst, bad, pairs = 0.0, 0, 0
    for L in layers:
        layer = build_layer(ext, T, L, shape)
        for t in range(tokens):
            ids_t, wts_t = route(xs[t], layer.router, layer.shared_gate, layer.K)
            y, ids, _ = ext.forward_router(xs[t], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)
            bad += int(not torch.equal(ids, ids_t))
            pairs += 1
            ref = ref_moe(xs[t], wts_t, slot_weights(T, L, ids_t.tolist()), torch.float32)
            worst = max(worst, ((y - ref).abs().max() / ref.abs().max()).item())
        del layer
    return worst, bad, pairs


def run_kernel(ext, layer, xs, routes):
    """One kernel call per token with the routes computed beforehand."""
    for t in range(xs.shape[0]):
        ext.forward(xs[t], layer.routed, layer.shared, *routes[t])


def describe(runs_ms, nbytes, peak):
    """Median, min and max over runs of ms per token, tok/s, GB/s and % of peak. A run is one whole pass."""
    def stats(vals):
        s = spread(vals)
        return {"median": round(s["median"], 3), "min": round(s["min"], 3), "max": round(s["max"], 3)}
    gbs = [nbytes / m / 1e6 for m in runs_ms]
    return {"ms_per_token_40_layers": stats(runs_ms),
            "tok_s": stats([1000 / m for m in runs_ms]),
            "gb_s": stats(gbs),
            "pct_of_peak": stats([100 * g / peak for g in gbs]),
            "runs_ms": [round(m, 4) for m in runs_ms]}


@pytest.fixture(scope="module")
def gguf_model():
    path = os.environ.get("GGUF")
    if not path or not os.path.exists(path):
        pytest.skip("set GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf to run")
    reader = GGUFReader(path)
    return reader, tensors(reader), model_shape(reader)


def test_quantized_matches_gguf_dequant(ext, gguf_model):
    _, T, shape = gguf_model
    worst, per = check_layers(ext, T, shape, correctness_layers(T, shape["layers"]))
    assert worst < REL_TOL, f"quantized kernel mismatch: {worst:.2e} per layer {per}"


def check_id_flag(ext, T, shape):
    """Device-side id check: an out-of-range routed id sets the flag, valid ids leave it clear."""
    layer = build_layer(ext, T, 0, shape)
    x = unit_rms(1, shape["H"], DEV)[0]
    ext.moe_error(True)
    bad = torch.tensor(list(range(shape["K"] - 1)) + [shape["E"]], dtype=torch.int32, device=DEV)
    ext.forward(x, layer.routed, layer.shared, bad, torch.ones(shape["K"] + 1, device=DEV))
    assert ext.moe_error(True), "device-side id check did not flag an out-of-range id"
    ext.forward(x, layer.routed, layer.shared, *route(x, layer.router, layer.shared_gate, layer.K))
    assert not ext.moe_error(False), "device-side id check flagged valid ids"


def test_id_flag(ext, gguf_model):
    _, T, shape = gguf_model
    check_id_flag(ext, T, shape)


def test_router_in_kernel_matches_torch(ext, gguf_model):
    _, T, shape = gguf_model
    worst, bad, pairs = check_router(ext, T, shape, correctness_layers(T, shape["layers"]))
    assert bad == 0, f"router ids differ from torch.route on {bad} of {pairs} token-layer pairs"
    assert worst < REL_TOL, f"router path mismatch on real weights: {worst:.2e}"


def test_graph_decode_matches_eager(ext, gguf_model):
    _, T, shape = gguf_model
    layer = build_layer(ext, T, 0, shape)
    x = unit_rms(8, shape["H"], DEV)
    err = graph_error(ext, layer, x)
    assert err == 0.0, f"graph replay differs from eager calls by {err:.3e}"


def main():
    from load_ext import load_ext
    path = os.environ.get("GGUF")
    if not path:
        sys.exit("set GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    peak = float(os.environ.get("PEAK_GB_S", "224"))
    out = os.environ.get("OUT", "kernel_q4.json")
    ext = load_ext()
    reader = GGUFReader(path)
    T, shape = tensors(reader), model_shape(reader)
    n = shape["layers"]
    print(f"device: {torch.cuda.get_device_name()}  file: {os.path.basename(path)}  shape: {shape}")

    layers = correctness_layers(T, n)
    print(f"correctness layers: {layers}")
    worst, per = check_layers(ext, T, shape, layers)
    for L in layers:
        print(f"  layer {L:2d} {layer_types(T, L)}: max rel err {per[L]:.2e}")
    if worst >= REL_TOL:
        print(f"FAIL: quantized kernel mismatch: {worst:.2e}")
        return 1
    check_id_flag(ext, T, shape)

    worst_r, bad_r, pairs_r = check_router(ext, T, shape, layers)
    print(f"router in kernel vs torch.route, 8 tokens per correctness layer: {pairs_r - bad_r}/{pairs_r} same ids, "
          f"max rel err {worst_r:.2e}")
    if bad_r or worst_r >= REL_TOL:
        print(f"FAIL: router in kernel: {bad_r} ids differ, max rel err {worst_r:.2e}")
        return 1

    xs = unit_rms(TOKENS, shape["H"], DEV)
    xp = unit_rms(PREFILL_TOKENS, shape["H"], DEV)
    names = ("decode", "decode_graph", "decode_host_router", "kernel", "prefill")
    per_layer = {k: [] for k in names}
    kbytes, rbytes = [], []
    id_bad, id_pairs, graph_err = 0, 0, 0.0
    for L in range(n):
        layer = build_layer(ext, T, L, shape)
        kbytes.append(layer.kernel_bytes)
        rbytes.append(layer.router_bytes)

        # the routes of every decode token: torch (for the kernel-only row) and the kernel's own router
        routes = [route(xs[t], layer.router, layer.shared_gate, layer.K) for t in range(TOKENS)]
        for t in range(TOKENS):
            ids = ext.forward_router(xs[t], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)[1]
            id_bad += int(not torch.equal(ids, routes[t][0]))
            id_pairs += 1

        per_layer["decode"].append(time_ms(partial(run_tokens_kernel, ext, layer, xs), runs=RUNS, events=False,
                                           per_call=TOKENS))
        g, last = capture_tokens(ext, layer, xs)
        g.replay()
        torch.cuda.synchronize()
        eager = ext.forward_router(xs[-1], layer.routed, layer.shared, layer.router, layer.shared_gate, layer.K)[0]
        graph_err = max(graph_err, (last - eager).abs().max().item())
        per_layer["decode_graph"].append(time_ms(g.replay, runs=RUNS, events=True, per_call=TOKENS))
        del g, last, eager
        per_layer["decode_host_router"].append(time_ms(partial(run_tokens, ext, layer, xs), runs=RUNS, events=False,
                                                       per_call=TOKENS))
        per_layer["kernel"].append(time_ms(partial(run_kernel, ext, layer, xs, routes), runs=RUNS, events=True,
                                           per_call=TOKENS))
        per_layer["prefill"].append(time_ms(partial(run_tokens_kernel, ext, layer, xp), runs=RUNS, events=False,
                                            per_call=PREFILL_TOKENS))
        del layer, routes
        torch.cuda.empty_cache()
        print(f"  layer {L:2d} timed", flush=True)

    def totals(key):
        return [sum(per_layer[key][L][r] for L in range(n)) for r in range(RUNS)]

    kb, rb = sum(kbytes), sum(rbytes)
    res = {"engine": "fused kernel (MoE block only)", "file": os.path.basename(path),
           "device": torch.cuda.get_device_name(), "peak_gb_s": peak, "runs": RUNS, "warmup": 1,
           "statistic": "median over runs; min and max over runs (whole passes over all layers)",
           "max_rel_err": float(f"{worst:.3g}"),
           "router_vs_torch_route": {"tokens_checked": id_pairs, "ids_differ": id_bad,
                                     "max_rel_err_8_tokens_per_layer": float(f"{worst_r:.3g}")},
           "graph_vs_eager_max_abs": graph_err,
           "bytes_per_token_40_layers": {"kernel": kb, "router": rb},
           "decode": {"tokens": TOKENS, **describe(totals("decode"), kb + rb, peak)},
           "decode_graph": {"tokens": TOKENS, **describe(totals("decode_graph"), kb + rb, peak)},
           "decode_host_router": {"tokens": TOKENS, **describe(totals("decode_host_router"), kb + rb, peak)},
           "prefill": {"prompt_tokens": PREFILL_TOKENS, **describe(totals("prefill"), kb + rb, peak)},
           "kernel_only": {"tokens": TOKENS, **describe(totals("kernel"), kb, peak)},
           "per_layer_ms": {k: [round(spread(v)["median"], 4) for v in per_layer[k]] for k in names}}
    assert not ext.moe_error(False), "device-side id check flagged valid ids"
    if id_bad or graph_err > 0:
        print(f"FAIL: router ids differ on {id_bad} of {id_pairs} decode tokens; graph error {graph_err:.3e}")
        return 1
    print(json.dumps(res))
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
