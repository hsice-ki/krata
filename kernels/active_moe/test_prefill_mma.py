"""Batched prefill MoE (prefill_mma.cu, INT8 tensor cores) against the per-token kernel (active_moe.cu).

The batched path must give the MoE output of one per-token kernel call per token, on the same routes.
    GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf pytest -v test_prefill_mma.py
The bf16 test needs only CUDA: bf16 banks take the per-token fallback inside prefill_forward.
"""
import os

import numpy as np
import pytest
import torch

from moe_testlib import ref_moe, route, synthetic_layer, synthetic_slot_weights, unit_rms

REL_TOL = 1e-3  # max abs error over max abs value, against the per-token kernel (which is 1e-4 from gguf)
DEV = "cuda"


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def raw_layer(T, L):
    """Raw quantized tensors of block L (uint8 on the GPU, with ggml type ids) and the fp32 router weights."""
    def raw(name):
        return torch.from_numpy(np.ascontiguousarray(T[name].data)).reshape(-1).to(DEV)

    def typ(name):
        return int(T[name].tensor_type)

    names = [f"blk.{L}.ffn_{p}_exps.weight" for p in ("gate", "up", "down")]
    snames = [f"blk.{L}.ffn_{p}_shexp.weight" for p in ("gate", "up", "down")]
    return {"routed": [(raw(n), typ(n)) for n in names],
            "shared": [(raw(n), typ(n)) for n in snames],
            "router": torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp.weight"].data, dtype=np.float32)).to(DEV),
            "shgate": torch.from_numpy(np.array(T[f"blk.{L}.ffn_gate_inp_shexp.weight"].data, dtype=np.float32)).to(DEV),
            "types": tuple(typ(n) for n in names + snames)}


def bank_args(layer, shape):
    """(routed, shared) as prefill_mma.cu takes them: (tensor, ggml type, rows, cols) per matrix."""
    H, I = shape["H"], shape["I"]
    dims = [(I, H), (I, H), (H, I)]
    routed = [(t, ty, r, c) for (t, ty), (r, c) in zip(layer["routed"], dims)]
    shared = [(t, ty, r, c) for (t, ty), (r, c) in zip(layer["shared"], dims)]
    return routed, shared


def banks(ext, layer, shape):
    """(routed, shared) Bank tuples of module `ext` (the per-token kernel takes Banks)."""
    routed, shared = bank_args(layer, shape)
    return (tuple(ext.Bank(*a) for a in routed), tuple(ext.Bank(*a) for a in shared))


def per_token(ext_tok, routed, shared, x, ids, wts):
    """Reference: one per-token kernel call per token, with the given routes."""
    return torch.stack([ext_tok.forward(x[t], routed, shared, ids[t].contiguous(), wts[t].contiguous())
                        for t in range(x.shape[0])])


def check_layer(ext_tok, ext_pre, T, shape, L, tokens, seed=0):
    """(max rel err of prefill against per-token calls on the same routes, routes equal torch.topk) for block L."""
    layer = raw_layer(T, L)
    r_tok, s_tok = banks(ext_tok, layer, shape)
    r_pre, s_pre = bank_args(layer, shape)
    torch.manual_seed(seed)
    xs = unit_rms(tokens, shape["H"], DEV)
    y, ids32, wts = ext_pre.prefill(xs, r_pre, s_pre, layer["router"], layer["shgate"], shape["K"])
    torch.cuda.synchronize()
    ids_ref = torch.stack([route(xs[t], layer["router"], layer["shgate"], shape["K"])[0] for t in range(tokens)])
    y_ref = per_token(ext_tok, r_tok, s_tok, xs, ids32, wts)
    return rel_err(y, y_ref), bool(torch.equal(ids32, ids_ref))


@pytest.fixture(scope="module")
def gguf_model():
    path = os.environ.get("GGUF")
    if not path or not os.path.exists(path):
        pytest.skip("set GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf to run")
    from gguf import GGUFReader
    import test_qwen36_gguf as qg
    reader = GGUFReader(path)
    return qg.tensors(reader), qg.model_shape(reader)


@pytest.fixture(scope="module")
def ext_pre(cuda):
    from load_ext import load_prefill_ext
    return load_prefill_ext()


@pytest.fixture(scope="module")
def ext_tok(cuda):
    from load_ext import load_ext
    return load_ext()


def test_prefill_matches_per_token_on_gguf_layers(ext_tok, ext_pre, gguf_model):
    import test_qwen36_gguf as qg
    T, shape = gguf_model
    worst = 0.0
    for L in qg.correctness_layers(T, shape["layers"]):
        err, same = check_layer(ext_tok, ext_pre, T, shape, L, tokens=64)
        assert same, f"layer {L}: routes differ from torch.topk"
        print(f"layer {L:2d} {qg.layer_types(T, L)}: max rel err {err:.2e}")
        worst = max(worst, err)
    assert worst < REL_TOL, f"batched prefill mismatch {worst:.2e}"


def test_prefill_small_batches(ext_tok, ext_pre, gguf_model):
    """T = 1 and T = 5: most experts are empty, and the shared expert covers every token."""
    T, shape = gguf_model
    for tokens in (1, 5):
        err, same = check_layer(ext_tok, ext_pre, T, shape, 0, tokens=tokens)
        assert same, f"{tokens} tokens: routes differ"
        assert err < REL_TOL, f"{tokens} tokens: rel err {err:.2e}"




def test_prefill_bf16_fallback_matches_reference(ext_tok, ext_pre):
    """bf16 banks are not on the mma path: prefill_forward runs the per-token ids path. Check it against the fp32
    reference on the routes it returns."""
    H, I, E, K = 2048, 512, 256, 8
    _, raw = synthetic_layer(ext_tok, H, I, E, K)
    gate, up = raw["gu"][:, :I].contiguous(), raw["gu"][:, I:].contiguous()
    sgate, sup = raw["shgu"][:I].contiguous(), raw["shgu"][I:].contiguous()
    routed = [(gate, ext_pre.BF16, I, H), (up, ext_pre.BF16, I, H), (raw["dn"], ext_pre.BF16, H, I)]
    shared = [(sgate, ext_pre.BF16, I, H), (sup, ext_pre.BF16, I, H), (raw["shdn"], ext_pre.BF16, H, I)]
    torch.manual_seed(3)
    xs = unit_rms(16, H, DEV)
    router = torch.randn(E, H, device=DEV) * 0.05
    shg = torch.randn(H, device=DEV) * 0.05
    y, ids32, wts = ext_pre.prefill(xs, routed, shared, router, shg, K)
    torch.cuda.synchronize()
    errs = []
    for t in range(16):
        ref = ref_moe(xs[t], wts[t], synthetic_slot_weights(raw, I, ids32[t].tolist()), torch.float32)
        errs.append(rel_err(y[t], ref))
    assert max(errs) < REL_TOL, f"bf16 fallback mismatch {max(errs):.2e}"
