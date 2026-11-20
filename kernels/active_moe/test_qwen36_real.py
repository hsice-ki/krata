"""Validate the fused active-MoE kernel on real Qwen3.6-35B-A3B MoE layers.

Fetches only one layer's MoE tensors from the Hugging Face safetensors shards with HTTP range
requests, runs the real router (softmax, top-8, renormalize) and compares the fused kernel with
the transformers Qwen3_5MoeSparseMoeBlock math. Hidden states are synthetic (unit-RMS random),
because producing real activations would need every earlier layer.
"""
import json, os, struct, subprocess, sys, time
import torch
import torch.nn.functional as F
from load_ext import load_ext

REPO = "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main/"
CACHE = os.environ.get("QWEN36_CACHE", os.path.expanduser("~/.cache/qwen36_moe_layers"))
LAYERS = [int(v) for v in os.environ.get("LAYERS", "0,20,39").split(",")]
TOKENS = int(os.environ.get("TOKENS", "32"))
K = 8


def curl(url, rng=None):
    cmd = ["curl", "-sSLf", url] + (["-r", rng] if rng else [])
    return subprocess.run(cmd, check=True, capture_output=True).stdout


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


def hf_block(x, w, fp32):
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


def route(x, w):
    probs = F.softmax(F.linear(x, w["gate.weight"]), dtype=torch.float, dim=-1)
    top, idx = torch.topk(probs, K)
    top = top / top.sum()
    sg = torch.sigmoid(F.linear(x.float(), w["shared_expert_gate.weight"].float()))
    return idx.to(torch.int32), torch.cat([top, sg]).float().contiguous()


def bench(fn, n=200):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def main():
    ext = load_ext()
    dev = "cuda"
    torch.manual_seed(0)
    print(f"device: {torch.cuda.get_device_name()}  layers: {LAYERS}  tokens/layer: {TOKENS}")
    worst = 0.0
    for layer in LAYERS:
        w = {k: v.to(dev).contiguous() for k, v in fetch_layer(layer).items()}
        # Banks are built once per layer: (gate, up, down) for routed and shared experts.
        E2I, H = w["experts.gate_up_proj"].shape[1], w["experts.gate_up_proj"].shape[2]
        I = E2I // 2
        routed = (*ext.Bank(w["experts.gate_up_proj"], ext.BF16, E2I, H).split_rows(I),
                  ext.Bank(w["experts.down_proj"], ext.BF16, H, I))
        shared = (ext.Bank(w["shared_expert.gate_proj.weight"], ext.BF16, I, H),
                  ext.Bank(w["shared_expert.up_proj.weight"], ext.BF16, I, H),
                  ext.Bank(w["shared_expert.down_proj.weight"], ext.BF16, H, I))
        e_fp32, e_bf16 = 0.0, 0.0
        for _ in range(TOKENS):
            x = torch.randn(2048, device=dev).bfloat16()
            ids, wts = route(x, w)
            y = ext.forward(x.float(), routed, shared, ids, wts)
            ref32 = hf_block(x, w, fp32=True)
            ref16 = hf_block(x, w, fp32=False).float()
            scale = ref32.abs().max().item()
            e_fp32 = max(e_fp32, (y - ref32).abs().max().item() / scale)
            e_bf16 = max(e_bf16, (ref16 - ref32).abs().max().item() / scale)
        worst = max(worst, e_fp32)
        x = torch.randn(2048, device=dev).bfloat16()
        xf = x.float()
        # router included so both timings cover the whole MoE block
        fused = lambda: ext.forward(xf, routed, shared, *route(x, w))
        tf = bench(fused)
        th = bench(lambda: hf_block(x, w, fp32=False))
        gb = 9 * 3 * 512 * 2048 * 2 / 1e9
        print(f"layer {layer:2d}: fused vs fp32 ref {e_fp32:.2e} (HF bf16 path vs fp32 ref {e_bf16:.2e}) | "
              f"fused {tf:.3f} ms ({gb / tf * 1e3:.0f} GB/s) vs HF bf16 block {th:.3f} ms ({th / tf:.1f}x)")
        del w, routed, shared
        torch.cuda.empty_cache()
    assert worst < 1e-3, f"fused kernel mismatch on real weights: {worst:.2e}"
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
