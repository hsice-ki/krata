"""Synthetic bf16 weights: the fused kernel against an fp32 reference, its time against a per-expert bf16 loop,
and the router inside the kernel (forward_router) against the torch router (moe_testlib.route).

pytest test_active_moe.py   checks correctness (skipped without CUDA)
python test_active_moe.py   checks correctness, then prints timings
"""
import sys

import torch

from moe_testlib import ref_moe, route, synthetic_layer, synthetic_slot_weights, time_ms, spread

H, I, E, K = 2048, 512, 256, 8  # synthetic shape, the same as the Qwen3.6-35B-A3B MoE block
REL_TOL = 1e-3


def _case(ext):
    """Layer, input, routes and the fp32 reference for the synthetic block."""
    layer, raw = synthetic_layer(ext, H, I, E, K)
    torch.manual_seed(1)
    x = torch.randn(layer.H, device="cuda", dtype=torch.bfloat16)
    ids = torch.randperm(layer.E, device="cuda")[:layer.K].to(torch.int32)
    w = torch.softmax(torch.randn(layer.K, device="cuda"), 0)
    wts = torch.cat([w, torch.sigmoid(torch.randn(1, device="cuda"))]).float()
    return layer, raw, x, ids, wts


def _check(ext, layer, raw, x, ids, wts):
    xf = x.float()  # the kernel takes fp32 x; bf16 values convert exactly
    ref = ref_moe(xf, wts, synthetic_slot_weights(raw, layer.I, ids.tolist()), torch.float32)
    out = ext.forward(xf, layer.routed, layer.shared, ids, wts)
    torch.cuda.synchronize()
    err = (out - ref).abs().max().item()
    return err / ref.abs().max().item()


def _router_check(ext, layer, raw, xf, router, shgate):
    """Kernel router against torch.route: ids in the same order, weights, and y against the fp32 reference."""
    ids_t, wts_t = route(xf, router, shgate, layer.K)
    ref = ref_moe(xf, wts_t, synthetic_slot_weights(raw, layer.I, ids_t.tolist()), torch.float32)
    y, ids, wts = ext.forward_router(xf, layer.routed, layer.shared, router, shgate, layer.K)
    torch.cuda.synchronize()
    return y, ref, ids, ids_t, wts, wts_t


def test_fused_matches_fp32_reference(ext):
    layer, raw, x, ids, wts = _case(ext)
    rel = _check(ext, layer, raw, x, ids, wts)
    assert rel < REL_TOL, f"fused kernel mismatch: relative error {rel:.3e}"


def test_router_in_kernel_matches_torch_route(ext):
    layer, raw = synthetic_layer(ext, H, I, E, K)
    torch.manual_seed(2)
    xf = torch.randn(H, device="cuda", dtype=torch.bfloat16).float()
    router = torch.randn(E, H, device="cuda") * H ** -0.5
    shgate = torch.randn(H, device="cuda") * H ** -0.5
    y, ref, ids, ids_t, wts, wts_t = _router_check(ext, layer, raw, xf, router, shgate)
    assert torch.equal(ids, ids_t), f"expert ids differ: kernel {ids.tolist()} torch {ids_t.tolist()}"
    assert torch.allclose(wts, wts_t, rtol=1e-5, atol=1e-7), f"weights differ: {wts.tolist()} vs {wts_t.tolist()}"
    rel = ((y - ref).abs().max() / ref.abs().max()).item()
    assert rel < REL_TOL, f"router path mismatch: relative error {rel:.3e}"


def test_router_ties_go_to_lower_index(ext):
    """Experts 3, 5 and 9 have identical router rows, so they tie exactly; the kernel must take the lowest index
    first (the order of a stable sort by probability, highest first)."""
    layer, raw = synthetic_layer(ext, H, I, E, K)
    torch.manual_seed(3)
    xf = torch.randn(H, device="cuda", dtype=torch.bfloat16).float()
    router = torch.randn(E, H, device="cuda") * H ** -0.5
    router[3] = xf * (3.0 / (xf @ xf))  # logit 3 for expert 3; the other logits are about N(0, 1)
    for e in (5, 9):
        router[e] = router[3]
    shgate = torch.randn(H, device="cuda") * H ** -0.5
    probs = torch.softmax(router @ xf, dim=-1, dtype=torch.float)
    assert probs[3] == probs[5] == probs[9], "the tied rows must give exactly equal probabilities"
    expect = torch.sort(probs, descending=True, stable=True).indices[:K].to(torch.int32)
    _, _, ids, _, _, _ = _router_check(ext, layer, raw, xf, router, shgate)
    assert ids.tolist()[:3] == [3, 5, 9], f"ties not in index order: {ids.tolist()}"
    assert torch.equal(ids, expect), f"kernel {ids.tolist()} vs stable sort {expect.tolist()}"


def main():
    from load_ext import load_ext
    ext = load_ext()
    layer, raw, x, ids, wts = _case(ext)
    rel = _check(ext, layer, raw, x, ids, wts)
    print(f"rel err to fp32 reference {rel:.3e}")
    if rel >= REL_TOL:
        print("FAIL: fused kernel mismatch")
        return 1

    xf = x.float()
    fused = lambda: ext.forward(xf, layer.routed, layer.shared, ids, wts)
    bf16_ref = lambda: ref_moe(x, wts, synthetic_slot_weights(raw, layer.I, ids.tolist()), torch.bfloat16)
    n = 200
    tf = spread(time_ms(lambda: [fused() for _ in range(n)], runs=7, events=True, per_call=n))
    tr = spread(time_ms(lambda: [bf16_ref() for _ in range(n)], runs=7, events=False, per_call=n))
    gbs = layer.kernel_bytes / tf["median"] / 1e6
    print(f"fused    {tf['median']:.4f} ms (min {tf['min']:.4f}, max {tf['max']:.4f}, 7 runs; {gbs:.1f} GB/s)")
    print(f"baseline {tr['median']:.4f} ms (min {tr['min']:.4f}, max {tr['max']:.4f}, 7 runs; "
          "torch per-expert bf16 loop, 9 slots)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
