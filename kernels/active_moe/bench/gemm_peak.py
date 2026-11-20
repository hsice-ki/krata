"""Library (cuBLAS / cuSPARSELt) matrix multiply throughput on the current GPU, per data type.

Large square GEMMs (n=8192, FP64 n=4096) are the best case for each data type. Prints one JSON line per test.
2:4 sparse uses torch's semi-structured sparse tensors when this torch build supports them.
"""
import json

import torch


def tops(fn, flops, runs=5):
    fn(); torch.cuda.synchronize()
    best = 1e30
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        best = min(best, a.elapsed_time(b) / 1e3)
    return flops / best / 1e12


def report(test, fn, n):
    try:
        print(json.dumps({"unit": "cublas", "test": test, "n": n, "tops": round(tops(fn, 2 * n ** 3), 3)}), flush=True)
    except Exception as e:  # report unsupported types instead of stopping
        print(json.dumps({"unit": "cublas", "test": test, "n": n, "error": str(e).splitlines()[0][:160]}), flush=True)


def main():
    n = 8192
    dev = "cuda"
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__}))
    for dt, name in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
        a, b = torch.randn(n, n, device=dev, dtype=dt), torch.randn(n, n, device=dev, dtype=dt)
        report(name, lambda a=a, b=b: a @ b, n)
    a, b = torch.randn(n, n, device=dev), torch.randn(n, n, device=dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    report("tf32", lambda: a @ b, n)
    torch.backends.cuda.matmul.allow_tf32 = False
    report("fp32", lambda: a @ b, n)
    ai = torch.randint(-128, 127, (n, n), device=dev, dtype=torch.int8)
    bi = torch.randint(-128, 127, (n, n), device=dev, dtype=torch.int8)
    report("int8", lambda: torch._int_mm(ai, bi), n)
    m = 4096
    ad, bd = torch.randn(m, m, device=dev, dtype=torch.float64), torch.randn(m, m, device=dev, dtype=torch.float64)
    report("fp64", lambda: ad @ bd, m)
    try:
        from torch.sparse import to_sparse_semi_structured
        mask = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.bool).tile(n, n // 4)
        for dt, name in ((torch.float16, "sparse_fp16"), (torch.int8, "sparse_int8")):
            w = (torch.randn(n, n, device=dev) * 10).to(dt) * mask
            x = (torch.randn(n, n, device=dev) * 10).to(dt)
            ws = to_sparse_semi_structured(w)
            if dt == torch.int8:
                report(name, lambda ws=ws, x=x: torch._int_mm(ws, x.t()), n)  # semi-structured int8 dispatch
            else:
                report(name, lambda ws=ws, x=x: ws @ x, n)
    except Exception as e:
        print(json.dumps({"unit": "cublas", "test": "sparse", "error": str(e).splitlines()[0][:160]}))


if __name__ == "__main__":
    main()
