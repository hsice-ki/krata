"""CPU-only checks, run in CI without a GPU: the router, the reference MoE, timing, byte counts and the
shapes read from GGUF metadata (on a tiny GGUF written here). Nothing in this file needs CUDA.

pytest test_cpu.py
"""
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGUFWriter

import test_qwen36_gguf as qg
from moe_testlib import expert_bytes, ref_moe, route, spread, time_ms, unit_rms


def test_route_top_k_is_renormalized_and_in_range():
    torch.manual_seed(0)
    E, H, K = 16, 32, 4
    router = torch.randn(E, H)
    shgate = torch.randn(1, H)
    ids, wts = route(torch.randn(H), router, shgate, K)
    assert ids.dtype == torch.int32 and ids.shape == (K,)
    assert ids.min() >= 0 and ids.max() < E
    assert len(set(ids.tolist())) == K  # top-k of distinct probabilities
    assert wts.shape == (K + 1,) and wts.dtype == torch.float32
    assert abs(wts[:K].sum().item() - 1.0) < 1e-6
    assert 0.0 < wts[K].item() < 1.0  # sigmoid of the shared gate


def test_route_accepts_1d_shared_gate():
    torch.manual_seed(1)
    router, shgate = torch.randn(8, 16), torch.randn(16)
    ids, wts = route(torch.randn(16), router, shgate, 2)
    assert wts.shape == (3,)


def test_ref_moe_zero_weights_give_zero():
    x = torch.randn(8)
    wts = torch.zeros(3)
    y = ref_moe(x, wts, lambda s: (torch.randn(4, 8), torch.randn(4, 8), torch.randn(8, 4)))
    assert torch.count_nonzero(y).item() == 0


def test_ref_moe_single_slot_matches_formula():
    torch.manual_seed(2)
    H, I = 8, 4
    x = torch.randn(H)
    Wg, Wu, Wd = torch.randn(I, H), torch.randn(I, H), torch.randn(H, I)
    wts = torch.tensor([0.25, 0.0])  # one routed slot, shared slot weight zero
    y = ref_moe(x, wts, lambda s: (Wg, Wu, Wd))
    expect = 0.25 * (Wd @ (F.silu(Wg @ x) * (Wu @ x)))
    assert torch.allclose(y, expect, atol=1e-6)


def test_ref_moe_bf16_close_to_fp32():
    torch.manual_seed(3)
    H, I = 64, 16
    x = torch.randn(H)
    mats = [(torch.randn(I, H) * H ** -0.5, torch.randn(I, H) * H ** -0.5, torch.randn(H, I) * I ** -0.5)
            for _ in range(3)]
    wts = torch.tensor([0.5, 0.3, 0.2])
    y32 = ref_moe(x, wts, lambda s: mats[s], torch.float32)
    y16 = ref_moe(x, wts, lambda s: mats[s], torch.bfloat16)
    assert (y16.float() - y32).abs().max() / y32.abs().max() < 2e-2


def test_unit_rms_rows_have_rms_one():
    x = unit_rms(5, 128, device="cpu")
    assert x.shape == (5, 128)
    assert torch.allclose(x.pow(2).mean(-1).sqrt(), torch.ones(5), atol=1e-5)


def test_time_ms_returns_one_value_per_run_wall_clock():
    calls = []
    times = time_ms(lambda: calls.append(1), warmup=2, runs=5, events=False, per_call=10)
    assert len(times) == 5 and all(t >= 0 for t in times)
    assert len(calls) == 2 + 5


def test_spread_median_min_max():
    s = spread([3.0, 1.0, 2.0, 5.0, 4.0, 6.0, 7.0])
    assert (s["median"], s["min"], s["max"], s["runs"]) == (4.0, 1.0, 7.0, 7)


def test_expert_bytes_counts_k_routed_and_whole_shared():
    E, K = 4, 2
    routed = [torch.zeros(E * 10, dtype=torch.uint8)]  # 10 bytes per expert
    shared = [torch.zeros(7, dtype=torch.uint8)]
    assert expert_bytes(routed, shared, E, K) == 10 * K + 7


def _write_tiny_gguf(path):
    H, I, E, K = 32, 8, 4, 2
    w = GGUFWriter(str(path), "qwen35moe")
    w.add_uint32("qwen35moe.block_count", 5)          # 4 decoder layers + 1 multi-token-prediction layer
    w.add_uint32("qwen35moe.nextn_predict_layers", 1)
    w.add_uint32("qwen35moe.embedding_length", H)
    w.add_uint32("qwen35moe.expert_feed_forward_length", I)
    w.add_uint32("qwen35moe.expert_count", E)
    w.add_uint32("qwen35moe.expert_used_count", K)
    for L in range(4):
        dt = np.float16 if L == 2 else np.float32      # one layer with a different quant type
        for part in ("gate", "up"):
            w.add_tensor(f"blk.{L}.ffn_{part}_exps.weight", np.zeros((E, I, H), dt))
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", np.zeros((E, H, I), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_model_shape_comes_from_gguf_metadata(tmp_path):
    path = tmp_path / "tiny.gguf"
    _write_tiny_gguf(path)
    reader = GGUFReader(str(path))
    shape = qg.model_shape(reader)
    assert shape == {"H": 32, "I": 8, "E": 4, "K": 2, "layers": 4}


def test_correctness_layers_cover_first_middle_last_and_type_changes(tmp_path):
    path = tmp_path / "tiny.gguf"
    _write_tiny_gguf(path)
    T = qg.tensors(GGUFReader(str(path)))
    assert qg.layer_types(T, 0) == ("F32", "F32", "F32")
    assert qg.layer_types(T, 2) == ("F16", "F16", "F32")
    assert qg.correctness_layers(T, 4) == [0, 2, 3]
