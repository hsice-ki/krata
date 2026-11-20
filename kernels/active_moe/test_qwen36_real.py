"""Validate the fused active-MoE kernel on real Qwen3.6-35B-A3B MoE layers.

Fetches only one layer's MoE tensors from the Hugging Face safetensors shards with HTTP range
requests, runs the real router (softmax, top-k, renormalize) and compares the fused kernel with
the transformers Qwen3_5MoeSparseMoeBlock math. Shapes come from the fetched tensors and the model's
config.json. Hidden states are synthetic (unit-RMS random), because producing real activations would
need every earlier layer.

pytest test_qwen36_real.py   (needs CUDA; fetches the layers on first use, then uses the cache)
python test_qwen36_real.py   (correctness, then timing with 7 runs, median/min/max)
"""
import json
import os
import struct
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from moe_testlib import Layer, expert_bytes, route, spread, time_ms, unit_rms

REPO = "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/"
CACHE = os.environ.get("QWEN36_CACHE", os.path.expanduser("~/.cache/qwen36_moe_layers"))
LAYERS = [int(v) for v in os.environ.get("LAYERS", "0,20,39").split(",")]
TOKENS = int(os.environ.get("TOKENS", "32"))
RUNS = 7
REL_TOL = 1e-3
DEV = "cuda"


def curl(url, rng=None):
    cmd = ["curl", "-sSLf", url] + (["-r", rng] if rng else [])
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def model_config():
    """Top-k and expert count from the model's config.json (cached next to the layers)."""
    path = os.path.join(CACHE, "config.json")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as f:
            f.write(curl(REPO + "config.json"))
    with open(path) as f:
        cfg = json.load(f)
    return cfg.get("text_config", cfg)


def fetch_layer(layer):
    path = os.path.join(CACHE, f"layer{layer}.pt")
    if os.path.exists(path):
        return torch.load(path)
    os.makedirs(CACHE, exist_ok=True)
    wmap = json.loads(curl(REPO + "model.safetensors.index.json"))["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp."
    names = [k for k in wmap if k.startswith(prefix)]
    out, headers = {}, {}
    for name in names:
        shard = wmap[name]
        if shard not in headers:
            n = struct.unpack("<Q", curl(REPO + shard, "0-7"))[0]
            headers[shard] = (8 + n, json.loads(curl(REPO + shard, f"8-{7 + n}")))
        base, hdr = headers[shard]
        meta = hdr[name]
        assert meta["dtype"] == "BF16", meta["dtype"]
        a, b = meta["data_offsets"]
        raw = curl(REPO + shard, f"{base + a}-{base + b - 1}")
        assert len(raw) == b - a, f"short read for {name}"
        out[name[len(prefix):]] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(meta["shape"])
    torch.save(out, path)
    return out


def hf_block(x, w, K, fp32):
    """transformers Qwen3_5MoeSparseMoeBlock for one token (x: [H])."""
    cast = (lambda t: t.float()) if fp32 else (lambda t: t)
    xx = cast(x)
    probs = F.softmax(F.linear(x, w["gate.weight"]), dtype=torch.float, dim=-1)
    top, idx = torch.topk(probs, K)
    top = (top / top.sum()).to(xx.dtype)
    y = torch.zeros_like(xx)
    for e, s in zip(idx.tolist(), top):
        g, u = F.linear(xx, cast(w["experts.gate_up_proj"][e])).chunk(2)
        y = y + F.linear(F.silu(g) * u, cast(w["experts.down_proj"][e])) * s
    sh = F.linear(F.silu(F.linear(xx, cast(w["shared_expert.gate_proj.weight"]))) *
                  F.linear(xx, cast(w["shared_expert.up_proj.weight"])),
                  cast(w["shared_expert.down_proj.weight"]))
    return y + torch.sigmoid(F.linear(xx, cast(w["shared_expert_gate.weight"]))) * sh


def build_layer(ext, w, K):
    """Layer over the fetched bf16 tensors. Shapes come from the tensors themselves."""
    E, E2I, H = w["experts.gate_up_proj"].shape
    I = E2I // 2
    routed = (*ext.Bank(w["experts.gate_up_proj"], ext.BF16, E2I, H).split_rows(I),
              ext.Bank(w["experts.down_proj"], ext.BF16, H, I))
    shared = (ext.Bank(w["shared_expert.gate_proj.weight"], ext.BF16, I, H),
              ext.Bank(w["shared_expert.up_proj.weight"], ext.BF16, I, H),
              ext.Bank(w["shared_expert.down_proj.weight"], ext.BF16, H, I))
    raw_r = [w["experts.gate_up_proj"], w["experts.down_proj"]]
    raw_s = [w["shared_expert.gate_proj.weight"], w["shared_expert.up_proj.weight"],
             w["shared_expert.down_proj.weight"]]
    return Layer(H=H, I=I, E=E, K=K, routed=routed, shared=shared,
                 kernel_bytes=expert_bytes(raw_r, raw_s, E, K),
                 router=w["gate.weight"], shared_gate=w["shared_expert_gate.weight"],
                 router_bytes=w["gate.weight"].nbytes + w["shared_expert_gate.weight"].nbytes)


def check_layer(ext, w, layer, xs_ref):
    """Worst relative error to the fp32 HF block (kernel), and the HF bf16 path's error to the same reference."""
    e_fp32, e_bf16 = 0.0, 0.0
    for x in xs_ref:
        ids, wts = route(x, layer.router, layer.shared_gate, layer.K)
        y = ext.forward(x.float(), layer.routed, layer.shared, ids, wts)
        ref32 = hf_block(x, w, layer.K, fp32=True)
        ref16 = hf_block(x, w, layer.K, fp32=False).float()
        scale = ref32.abs().max().item()
        e_fp32 = max(e_fp32, (y - ref32).abs().max().item() / scale)
        e_bf16 = max(e_bf16, (ref16 - ref32).abs().max().item() / scale)
    return e_fp32, e_bf16


def sample_inputs(H, n):
    """Unit-RMS bf16 inputs, as the HF block sees them."""
    return [t.bfloat16() for t in unit_rms(n, H, DEV)]


@pytest.mark.parametrize("layer_id", LAYERS)
def test_real_layer_matches_fp32_hf_block(ext, layer_id):
    K = model_config()["num_experts_per_tok"]
    w = {k: v.to(DEV).contiguous() for k, v in fetch_layer(layer_id).items()}
    layer = build_layer(ext, w, K)
    torch.manual_seed(0)
    e_fp32, _ = check_layer(ext, w, layer, sample_inputs(layer.H, TOKENS))
    assert e_fp32 < REL_TOL, f"layer {layer_id}: fused kernel mismatch on real weights: {e_fp32:.2e}"


def time_fused(ext, layer, x, K):
    """Kernel ms per block, router included, wall clock: the same work as time_hf."""
    xf = x.float()
    def calls():
        for _ in range(200):
            ext.forward(xf, layer.routed, layer.shared, *route(x, layer.router, layer.shared_gate, K))
    return spread(time_ms(calls, runs=RUNS, events=False, per_call=200))


def time_hf(w, x, K):
    """transformers' bf16 MoE block for one token, wall clock."""
    def calls():
        for _ in range(200):
            hf_block(x, w, K, fp32=False)
    return spread(time_ms(calls, runs=RUNS, events=False, per_call=200))


def main():
    from load_ext import load_ext
    ext = load_ext()
    K = model_config()["num_experts_per_tok"]
    torch.manual_seed(0)
    print(f"device: {torch.cuda.get_device_name()}  layers: {LAYERS}  tokens/layer: {TOKENS}  K: {K}")
    worst = 0.0
    for layer_id in LAYERS:
        w = {k: v.to(DEV).contiguous() for k, v in fetch_layer(layer_id).items()}
        layer = build_layer(ext, w, K)
        e_fp32, e_bf16 = check_layer(ext, w, layer, sample_inputs(layer.H, TOKENS))
        worst = max(worst, e_fp32)
        x = sample_inputs(layer.H, 1)[0]
        tf = time_fused(ext, layer, x, K)
        th = time_hf(w, x, K)
        gb = layer.kernel_bytes / 1e9
        print(f"layer {layer_id:2d}: fused vs fp32 ref {e_fp32:.2e} (HF bf16 path vs fp32 ref {e_bf16:.2e}) | "
              f"fused {tf['median']:.3f} ms [{tf['min']:.3f}-{tf['max']:.3f}] ({gb / tf['median'] * 1e3:.0f} GB/s) "
              f"vs HF bf16 block {th['median']:.3f} ms ({th['median'] / tf['median']:.1f}x)")
        del w, layer
        torch.cuda.empty_cache()
    if worst >= REL_TOL:
        print(f"FAIL: fused kernel mismatch on real weights: {worst:.2e}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
