"""Edge cases the kernel must get right: K=1 (one routed expert plus the shared one) and duplicate routed ids
(the same expert named twice, as a router can return on a tie). Both are checked against the fp32 reference.

pytest test_edge_cases.py   (skipped without CUDA)
python test_edge_cases.py   runs the same checks
"""
import sys

import torch

from moe_testlib import ref_moe, synthetic_layer, synthetic_slot_weights

H, I, E = 2048, 512, 16
REL_TOL = 1e-3


def _rel_err(ext, ids, seed):
    """Relative error of the fused output against the fp32 reference for the given routed ids."""
    layer, raw = synthetic_layer(ext, H, I, E, len(ids), seed=seed)
    torch.manual_seed(seed + 100)
    x = torch.randn(H, device="cuda", dtype=torch.bfloat16).float()
    ids_t = torch.tensor(ids, dtype=torch.int32, device="cuda")
    wts = torch.softmax(torch.randn(len(ids), device="cuda"), 0)
    wts = torch.cat([wts, torch.sigmoid(torch.randn(1, device="cuda"))]).float()
    ref = ref_moe(x, wts, synthetic_slot_weights(raw, I, ids), torch.float32)
    out = ext.forward(x, layer.routed, layer.shared, ids_t, wts)
    torch.cuda.synchronize()
    return (out - ref).abs().max().item() / ref.abs().max().item()


CASES = {
    "K=1": [5],
    "duplicate ids": [3, 3, 7, 3, 0, 7, 12, 3],
    "all ids equal": [9] * 8,
}


def test_k1_matches_reference(ext):
    rel = _rel_err(ext, CASES["K=1"], seed=1)
    assert rel < REL_TOL, f"K=1 mismatch: {rel:.3e}"


def test_duplicate_ids_match_reference(ext):
    rel = _rel_err(ext, CASES["duplicate ids"], seed=2)
    assert rel < REL_TOL, f"duplicate ids mismatch: {rel:.3e}"


def test_all_ids_equal_matches_reference(ext):
    rel = _rel_err(ext, CASES["all ids equal"], seed=3)
    assert rel < REL_TOL, f"all-equal ids mismatch: {rel:.3e}"


def main():
    from load_ext import load_ext
    ext = load_ext()
    worst = 0.0
    for seed, (name, ids) in enumerate(CASES.items(), start=1):
        rel = _rel_err(ext, ids, seed)
        worst = max(worst, rel)
        print(f"{name}: rel err {rel:.3e}")
    if worst >= REL_TOL:
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
