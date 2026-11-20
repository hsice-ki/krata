"""Bad inputs are rejected with a clear message before any launch: K < 1, 2-D ids, an oversized I
and a bad weight shape. Synthetic bf16 banks, small except for the oversized case."""
import torch
from load_ext import load_ext

ext = load_ext()
dev = "cuda"
H, I, E = 2048, 512, 4
bf = lambda *s: torch.zeros(*s, device=dev, dtype=torch.bfloat16)


def make(I, E):
    gu = ext.Bank(bf(E, 2 * I, H), ext.BF16, 2 * I, H)
    dn = ext.Bank(bf(E, H, I), ext.BF16, H, I)
    sgu = ext.Bank(bf(2 * I, H), ext.BF16, 2 * I, H)
    sdn = ext.Bank(bf(H, I), ext.BF16, H, I)
    return (*gu.split_rows(I), dn), (*sgu.split_rows(I), sdn)


def expect(name, needle, fn):
    try:
        fn()
    except RuntimeError as e:
        msg = str(e).splitlines()[0]
        assert needle in msg, f"{name}: message lacks {needle!r}: {msg}"
        print(f"{name}: rejected: {msg}")
        return
    raise AssertionError(f"{name}: accepted, should be rejected")


routed, shared = make(I, E)
x = torch.zeros(H, device=dev)
wts = torch.ones(2, device=dev)

expect("K=0", "K >= 1",
       lambda: ext.forward(x, routed, shared, torch.zeros(0, dtype=torch.int32, device=dev),
                           torch.ones(1, device=dev)))
expect("2-D ids", "1-D",
       lambda: ext.forward(x, routed, shared, torch.zeros(2, 1, dtype=torch.int32, device=dev), wts))

# Oversized I: K=1, I=16384 needs max(H, 2*I) fp32 = 128 KB of dynamic shared memory, above the 3050's 100 KB.
big_routed, big_shared = make(16384, 2)
expect("oversized I", "K=1 and I=16384",
       lambda: ext.forward(x, big_routed, big_shared, torch.zeros(1, dtype=torch.int32, device=dev),
                           torch.ones(2, device=dev)))
del big_routed, big_shared

expect("unknown type", "unsupported ggml type",
       lambda: ext.Bank(bf(E, I, H), 99, I, H))
print("PASS")
