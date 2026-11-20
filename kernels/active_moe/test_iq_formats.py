"""IQ2_XS, IQ3_XXS and IQ3_S experts in the fused kernel, against the same MoE math on dequantized weights.

Reference weights: gguf.quants.dequantize for IQ2_XS. The gguf package has no IQ3 dequantizer, so IQ3_XXS and
IQ3_S use `dequant_iq3`, a numpy port of ggml's dequantize_row_iq3_xxs and dequantize_row_iq3_s (ggml-quants.c).
Its grid tables are read from iq_formats.cuh, the same tables the kernel uses.

Rows are random bytes with each block's fp16 scale set to a finite value. Every other bit pattern is a valid IQ
block, so this covers all grid entries and sign patterns. test_qwen36_gguf.py covers real rows of the Q formats.

pytest test_iq_formats.py   (needs CUDA)
python test_iq_formats.py   prints the relative error per type
"""
import os
import re
import sys

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

from moe_testlib import ref_moe, unit_rms

REL_TOL = 1e-3
H, I, E, K = 2048, 512, 8, 4
TOKENS = 8
DEV = "cuda"

# ggml type id, block bytes (ggml-common.h), gguf type for the dequantizer (None: no gguf dequantizer)
TYPES = {
    "IQ2_XS": (17, 74, GGMLQuantizationType.IQ2_XS),
    "IQ3_XXS": (18, 98, None),
    "IQ3_S": (21, 110, None),
}

_CUDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iq_formats.cuh")


def grid_tables():
    """The grid and sign tables from iq_formats.cuh, as numpy arrays."""
    text = open(_CUDA).read()
    out = {}
    for m in re.finditer(r"__constant__ const (uint64_t|uint32_t|uint8_t) (\w+)\[(\d+)\] = \{([^}]*)\};", text):
        ctype, name, size, body = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        vals = [int(t, 16) if t.startswith("0x") else int(t) for t in re.findall(r"0x[0-9a-fA-F]+|\d+", body)]
        assert len(vals) == size, f"{name}: {len(vals)} entries, declared {size}"
        out[name] = np.array(vals, dtype=np.uint64 if ctype == "uint64_t" else np.uint32 if ctype == "uint32_t" else np.uint8)
    return out


def dequant_iq3(blocks, kind, T):
    """Numpy port of ggml's dequantize_row_iq3_xxs / dequantize_row_iq3_s. blocks: uint8 [nb, bytes]. Returns fp32 [nb, 256]."""
    B = blocks.astype(np.uint32)
    d = blocks[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)
    shifts = np.arange(4, dtype=np.uint32) * 8
    out = np.empty((B.shape[0], 256), np.float32)
    for ib in range(8):
        if kind == "IQ3_XXS":
            aux = B[:, 66 + 4 * ib] | (B[:, 67 + 4 * ib] << 8) | (B[:, 68 + 4 * ib] << 16) | (B[:, 69 + 4 * ib] << 24)
            db = d * (0.5 + (aux >> 28)) * 0.5
        else:
            sc = B[:, 106 + ib // 2]
            db = d * (1 + 2 * ((sc >> 4) if ib & 1 else (sc & 15)))
        for l in range(4):
            if kind == "IQ3_XXS":
                g1 = T["iq3xxs_grid"][B[:, 2 + 8 * ib + 2 * l]]
                g2 = T["iq3xxs_grid"][B[:, 3 + 8 * ib + 2 * l]]
                sg = T["ksigns_iq2xs"][(aux >> (7 * l)) & 127].astype(np.uint32)
            else:
                qh = B[:, 66 + ib]
                g1 = T["iq3s_grid"][B[:, 2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 256)]
                g2 = T["iq3s_grid"][B[:, 3 + 8 * ib + 2 * l] | ((qh << (7 - 2 * l)) & 256)]
                sg = B[:, 74 + 4 * ib + l]
            mags = np.concatenate([(g1[:, None] >> shifts) & 255, (g2[:, None] >> shifts) & 255], axis=1).astype(np.int32)
            neg = (sg[:, None] >> np.arange(8, dtype=np.uint32)) & 1
            vals = np.where(neg == 1, -mags, mags).astype(np.float32)
            out[:, 32 * ib + 8 * l: 32 * ib + 8 * l + 8] = db[:, None] * vals
    return out


def dequant_matrix(raw, name, rows, cols, T):
    """fp32 [rows, cols] from raw uint8 [rows, row_bytes] of one IQ type."""
    _, nbytes, gguf_type = TYPES[name]
    if gguf_type is not None:
        return dequantize(raw, gguf_type).astype(np.float32).reshape(rows, cols)
    blocks = raw.reshape(rows * cols // 256, nbytes)
    return dequant_iq3(blocks, name, T).reshape(rows, cols)


def random_rows(rng, n_rows, cols, nbytes):
    """Random uint8 [n_rows, cols // 256 * nbytes] rows with finite fp16 block scales."""
    nb = cols // 256
    raw = rng.integers(0, 256, size=(n_rows, nb, nbytes), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.5, (n_rows, nb)) * rng.choice([-1.0, 1.0], (n_rows, nb)) * 0.02).astype(np.float16)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    return raw.reshape(n_rows, nb * nbytes)


def max_rel_err(ext, name, seed=0):
    """Max over tokens of max|y_kernel - y_ref| / max|y_ref| for one random MoE block of this IQ type."""
    tid, nbytes, _ = TYPES[name]
    T = grid_tables()
    rng = np.random.default_rng(seed)
    shapes = {"gate": (I, H), "up": (I, H), "down": (H, I)}
    raws = {}
    for part, (r, c) in shapes.items():
        raws[part] = random_rows(rng, E * r, c, nbytes).reshape(E, r * (c // 256 * nbytes))
        raws["s_" + part] = random_rows(rng, r, c, nbytes)
    banks = {}
    for part, (r, c) in shapes.items():
        banks[part] = torch.from_numpy(raws[part].reshape(-1).copy()).to(DEV)
        banks["s_" + part] = torch.from_numpy(raws["s_" + part].reshape(-1).copy()).to(DEV)
    routed = tuple(ext.Bank(banks[p], tid, r, c) for p, (r, c) in shapes.items())
    shared = tuple(ext.Bank(banks["s_" + p], tid, r, c) for p, (r, c) in shapes.items())
    # fp32 weights of the same bytes, for the reference
    deq = {}
    for part, (r, c) in shapes.items():
        deq[part] = torch.from_numpy(np.stack([dequant_matrix(raws[part][e].reshape(r, -1), name, r, c, T)
                                               for e in range(E)])).to(DEV)
        deq["s_" + part] = torch.from_numpy(dequant_matrix(raws["s_" + part], name, r, c, T)).to(DEV)

    def slot_weights(ids):
        def weights(s):
            if s < len(ids):
                return tuple(deq[p][ids[s]] for p in ("gate", "up", "down"))
            return tuple(deq["s_" + p] for p in ("gate", "up", "down"))
        return weights

    xs = unit_rms(TOKENS, H, DEV)
    torch.manual_seed(seed)
    worst = 0.0
    for t in range(TOKENS):
        ids = torch.randperm(E, device=DEV)[:K].to(torch.int32)
        wts = torch.cat([torch.softmax(torch.randn(K, device=DEV), 0), torch.sigmoid(torch.randn(1, device=DEV))]).float()
        y = ext.forward(xs[t], routed, shared, ids, wts)
        ref = ref_moe(xs[t], wts, slot_weights(ids.tolist()), torch.float32)
        worst = max(worst, ((y - ref).abs().max() / ref.abs().max()).item())
    torch.cuda.synchronize()
    return worst


@pytest.mark.parametrize("name", list(TYPES))
def test_iq_type_matches_dequantized(ext, name):
    rel = max_rel_err(ext, name)
    assert rel < REL_TOL, f"{name}: relative error {rel:.3e} against the dequantized weights"


def test_bank_rejects_partial_block(ext):
    """A row that is not a whole number of 256-value blocks is rejected, for every IQ type."""
    for name, (tid, _, _) in TYPES.items():
        with pytest.raises(RuntimeError, match="multiple of 256"):
            ext.Bank(torch.zeros(1024, dtype=torch.uint8, device=DEV), tid, 2, 128)


def main():
    from load_ext import load_ext
    ext = load_ext()
    worst = 0.0
    for name in TYPES:
        rel = max_rel_err(ext, name)
        worst = max(worst, rel)
        ref = "gguf.quants.dequantize" if TYPES[name][2] is not None else "numpy port of ggml dequantize_row"
        print(f"{name:8s} max relative error {rel:.3e} (reference: {ref})")
    print("PASS" if worst < REL_TOL else "FAIL")
    return 0 if worst < REL_TOL else 1


if __name__ == "__main__":
    sys.exit(main())
