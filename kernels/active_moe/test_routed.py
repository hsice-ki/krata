"""forward_routed (no shared expert) against the fp32 reference, at the Qwen3.5-2B-MoE shape, and the
12-slot limit. pytest test_routed.py   (skipped without CUDA)
"""
import pytest
import torch

from moe_testlib import ref_moe, synthetic_layer, synthetic_slot_weights, unit_rms

H, I, E, K = 2048, 192, 32, 12


@pytest.mark.parametrize("k", [1, 8, 11, 12])
def test_routed_matches_reference(ext, k):
    layer, raw = synthetic_layer(ext, H, I, E, k)
    for x in unit_rms(4, H):
        ids = torch.randperm(E, device="cuda")[:k].to(torch.int32)
        wts = torch.softmax(torch.randn(k, device="cuda"), 0)
        got = ext.forward_routed(x, layer.routed, ids, wts)
        ref = ref_moe(x, wts, synthetic_slot_weights(raw, I, ids.tolist()))
        assert (got - ref).norm() / ref.norm() < 1e-2
    assert not ext.moe_error(clear=True)


def test_more_than_12_slots_rejected(ext):
    layer, _ = synthetic_layer(ext, H, I, E, K)
    x = unit_rms(1, H)[0]
    ids = torch.arange(13, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="12 slots"):
        ext.forward_routed(x, layer.routed, ids, torch.ones(13, device="cuda"))
    with pytest.raises(RuntimeError, match="12 slots"):
        ext.forward(x, layer.routed, layer.shared, ids[:12], torch.ones(13, device="cuda"))
