"""Shared helpers for the fused active-MoE tests: the Layer record, the router, the reference MoE,
timing and the input generator. Every test imports these, so each one exists once.

Nothing here knows a model's shape. Shapes come from tensors (`Layer`) or from GGUF metadata
(test_qwen36_gguf.py). Only `synthetic_layer` takes shapes, and it has no defaults of its own
beyond the arguments its callers pass.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class Layer:
    """One MoE block as the kernel sees it.

    H, I, E, K: hidden size (gate.cols), expert width (gate.rows), experts in the bank, routed experts per token.
    routed, shared: (gate, up, down) Bank objects, over all E experts and over the one shared expert.
    router, shared_gate: fp32 or bf16 router weights, or None when the test brings its own routes.
    kernel_bytes: bytes one kernel call reads (K routed experts plus the whole shared expert).
    router_bytes: bytes the router reads per token (router and shared gate).
    """
    H: int
    I: int
    E: int
    K: int
    routed: tuple
    shared: tuple
    kernel_bytes: int
    router: Optional[torch.Tensor] = None
    shared_gate: Optional[torch.Tensor] = None
    router_bytes: int = 0


def expert_bytes(tensors_routed, tensors_shared, E, K):
    """Bytes one kernel call reads, from the nbytes of the tensors it reads: K of E routed experts, then the shared expert."""
    return sum(t.nbytes // E * K for t in tensors_routed) + sum(t.nbytes for t in tensors_shared)


def route(x, router, shared_gate, K):
    """Router as in the Qwen MoE block: softmax over E, top-K, renormalized. The shared expert's weight
    is sigmoid(shared_gate . x) and comes last. Returns (ids int32 [K], wts fp32 [K+1]).
    Written with the fewest ops: the router runs on the host for every token and layer."""
    probs = torch.softmax(router @ x, dim=-1, dtype=torch.float)
    top, idx = torch.topk(probs, K)
    sg = torch.sigmoid(shared_gate.float() @ x.float()).reshape(1)
    return idx.to(torch.int32), torch.cat([top / top.sum(), sg])


def ref_moe(x, wts, slot_weights: Callable[[int], tuple], dtype=torch.float32):
    """Reference MoE block. Slot s (0..K-1) is a routed expert, slot K is the shared expert, and
    slot_weights(s) returns its (gate [I, H], up [I, H], down [H, I]). The math runs in `dtype`.
    The fp32 result is the correctness reference; bf16 is the timing baseline (a per-expert torch loop)."""
    x = x.to(dtype)
    y = torch.zeros(x.shape[0], device=x.device, dtype=dtype)
    for s in range(wts.numel()):
        Wg, Wu, Wd = (t.to(dtype) for t in slot_weights(s))
        a = F.silu(Wg @ x) * (Wu @ x)
        y = y + wts[s].to(dtype) * (Wd @ a)
    return y


def synthetic_layer(ext, H, I, E, K, device="cuda", seed=0):
    """Random bf16 MoE block of the given shape. Returns (Layer, raw) where raw holds the bf16 tensors
    (gu [E, 2I, H], dn [E, H, I], shgu [2I, H], shdn [H, I]) for the reference."""
    torch.manual_seed(seed)
    gu = torch.randn(E, 2 * I, H, device=device, dtype=torch.bfloat16) * H ** -0.5
    dn = torch.randn(E, H, I, device=device, dtype=torch.bfloat16) * I ** -0.5
    shgu = torch.randn(2 * I, H, device=device, dtype=torch.bfloat16) * H ** -0.5
    shdn = torch.randn(H, I, device=device, dtype=torch.bfloat16) * I ** -0.5
    routed = (*ext.Bank(gu, ext.BF16, 2 * I, H).split_rows(I), ext.Bank(dn, ext.BF16, H, I))
    shared = (*ext.Bank(shgu, ext.BF16, 2 * I, H).split_rows(I), ext.Bank(shdn, ext.BF16, H, I))
    layer = Layer(H=H, I=I, E=E, K=K, routed=routed, shared=shared,
                  kernel_bytes=expert_bytes([gu, dn], [shgu, shdn], E, K))
    return layer, {"gu": gu, "dn": dn, "shgu": shgu, "shdn": shdn}


def synthetic_slot_weights(raw, I, ids):
    """slot_weights for ref_moe over synthetic_layer's raw tensors. ids: the K routed expert indices."""
    def weights(s):
        if s < len(ids):
            return raw["gu"][ids[s], :I], raw["gu"][ids[s], I:], raw["dn"][ids[s]]
        return raw["shgu"][:I], raw["shgu"][I:], raw["shdn"]
    return weights


def unit_rms(n, H, device="cuda"):
    """n random fp32 vectors of length H, each scaled to RMS 1 (like normalized hidden states)."""
    x = torch.randn(n, H, device=device)
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_ms(fn, warmup=1, runs=7, events=True, per_call=1):
    """Milliseconds per call, one value per run. `fn` makes `per_call` calls per run; values are divided by it.
    events=True times the GPU stream with CUDA events. events=False is wall clock, which includes the
    Python and launch overhead of the calls (use it when the work includes host code, such as a router)."""
    for _ in range(warmup):
        fn()
    _sync()
    out = []
    for _ in range(runs):
        if events:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
        else:
            t0 = time.perf_counter()
            fn()
            _sync()
            ms = (time.perf_counter() - t0) * 1e3
        out.append(ms / per_call)
    return out


def spread(values):
    """Median, min and max of one list of run results."""
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "runs": len(values)}
