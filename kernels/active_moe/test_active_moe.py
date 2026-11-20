"""Synthetic-weights correctness check and benchmark for the fused active-MoE kernel."""
import time, torch
from load_ext import load_ext

ext = load_ext()

H, I, E, K = 2048, 512, 256, 8   # Qwen3.6-35B-A3B-like MoE shape
dev = "cuda"
torch.manual_seed(0)
x  = torch.randn(H, device=dev, dtype=torch.bfloat16)
gu = (torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * H ** -0.5)
dn = (torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * I ** -0.5)
shgu = (torch.randn(2 * I, H, device=dev, dtype=torch.bfloat16) * H ** -0.5)
shdn = (torch.randn(H, I, device=dev, dtype=torch.bfloat16) * I ** -0.5)
ids = torch.randperm(E, device=dev)[:K].to(torch.int32)
# Banks are built once: (gate, up, down) for the routed experts and for the shared expert.
routed = (*ext.Bank(gu, ext.BF16, 2 * I, H).split_rows(I), ext.Bank(dn, ext.BF16, H, I))
shared = (*ext.Bank(shgu, ext.BF16, 2 * I, H).split_rows(I), ext.Bank(shdn, ext.BF16, H, I))
xf = x.float()  # the kernel takes fp32 x; bf16 values convert exactly
w = torch.softmax(torch.randn(K, device=dev), 0)
wts = torch.cat([w, torch.sigmoid(torch.randn(1, device=dev))]).float()

def reference_bf16():
    # per-expert bf16 matmuls, like a naive multi-launch decode step
    y = torch.zeros(H, device=dev, dtype=torch.bfloat16)
    for s in range(K + 1):
        Wgu, Wdn = (gu[ids[s]], dn[ids[s]]) if s < K else (shgu, shdn)
        a = torch.nn.functional.silu(Wgu[:I] @ x) * (Wgu[I:] @ x)
        y = y + (wts[s].to(torch.bfloat16) * (Wdn @ a))
    return y

def reference():
    xf = x.float()
    y = torch.zeros(H, device=dev)
    for s in range(K + 1):
        Wgu, Wdn = (gu[ids[s]], dn[ids[s]]) if s < K else (shgu, shdn)
        g = Wgu[:I].float() @ xf
        u = Wgu[I:].float() @ xf
        a = torch.nn.functional.silu(g) * u
        y += wts[s] * (Wdn.float() @ a)
    return y

def fused():
    return ext.forward(xf, routed, shared, ids, wts)

ref = reference()
out = fused()
torch.cuda.synchronize()
err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max abs err {err:.3e}, rel to max {rel:.3e}")
assert rel < 1e-3, "fused kernel mismatch"

def bench(fn, n=200):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3

tf, tr = bench(fused), bench(reference_bf16, 200)
bytes_read = (K + 1) * (2 * I * H + H * I) * 2
print(f"fused    {tf:.4f} ms  ({bytes_read / tf / 1e6:.1f} GB/s effective)")
print(f"baseline {tr:.4f} ms  (torch per-expert bf16 loop, 9 slots)")
print("PASS")
