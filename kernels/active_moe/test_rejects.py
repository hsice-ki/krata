"""Bad inputs are rejected with a clear message before any launch: K < 1, 2-D ids, out-of-range ids, a wts
vector of the wrong length, an oversized I and an unknown weight type. Out-of-range ids are not rejected here:
the device flags them (test_out_of_range_id_sets_device_flag). Synthetic bf16 banks, small except
for the oversized case.

pytest test_rejects.py   (skipped without CUDA)
python test_rejects.py   runs the same checks and prints each message
"""
import sys

import pytest
import torch

from moe_testlib import synthetic_layer

H, I, E = 2048, 512, 4
OVERSIZED_I = 16384  # K=1, I=16384 needs max(H, 2*I) fp32 = 128 KB of dynamic shared memory, above the 3050's 100 KB


def _dev_zeros(*shape, dtype=torch.float32):
    return torch.zeros(*shape, device="cuda", dtype=dtype)


def _reject_cases(ext):
    """(name, expected message fragment, callable). Each callable must raise RuntimeError."""
    layer, _ = synthetic_layer(ext, H, I, E, 1)
    x = _dev_zeros(H)
    big, _ = synthetic_layer(ext, H, OVERSIZED_I, 2, 1)
    big_x = _dev_zeros(H)
    ones2 = torch.ones(2, device="cuda")
    no_ids = torch.zeros(0, dtype=torch.int32, device="cuda")
    return [
        ("K=0", "K >= 1",
         lambda: ext.forward(x, layer.routed, layer.shared, no_ids, torch.ones(1, device="cuda"))),
        ("2-D ids", "1-D",
         lambda: ext.forward(x, layer.routed, layer.shared,
                             torch.zeros(2, 1, dtype=torch.int32, device="cuda"), ones2)),
        ("wts too short", "K+1 = 2 entries",
         lambda: ext.forward(x, layer.routed, layer.shared,
                             torch.zeros(1, dtype=torch.int32, device="cuda"), torch.ones(1, device="cuda"))),
        ("oversized I", f"K=1 and I={OVERSIZED_I}",
         lambda: ext.forward(big_x, big.routed, big.shared,
                             torch.zeros(1, dtype=torch.int32, device="cuda"), ones2)),
        ("unknown type", "unsupported ggml type",
         lambda: ext.Bank(_dev_zeros(E, I, H, dtype=torch.bfloat16), 99, I, H)),
    ]


def _expect(name, needle, fn):
    with pytest.raises(RuntimeError) as info:
        fn()
    msg = str(info.value).splitlines()[0]
    assert needle in msg, f"{name}: message lacks {needle!r}: {msg}"
    return msg


@pytest.mark.parametrize("index", range(5))
def test_bad_input_rejected(ext, index):
    name, needle, fn = _reject_cases(ext)[index]
    _expect(name, needle, fn)


def _device_flag_cases(ext):
    layer, _ = synthetic_layer(ext, H, I, E, 1)
    x = _dev_zeros(H)
    ones2 = torch.ones(2, device="cuda")
    return [(bad, lambda bad=bad: ext.forward(x, layer.routed, layer.shared,
                                              torch.tensor([bad], dtype=torch.int32, device="cuda"), ones2))
            for bad in (E, -1)]


def _router_reject_cases(ext):
    """Router path (forward_router): bad router shape, K=0 and K above E, each with its message fragment."""
    layer, _ = synthetic_layer(ext, H, I, E, 1)
    x = _dev_zeros(H)
    good_router = _dev_zeros(E, H)
    gate = _dev_zeros(H)
    return [
        ("router shape", f"router must be a contiguous fp32 CUDA tensor [E, H] = [{E}, {H}]",
         lambda: ext.forward_router(x, layer.routed, layer.shared, _dev_zeros(E - 1, H), gate, 1)),
        ("K=0 (router)", "K must be at least 1", lambda: ext.forward_router(x, layer.routed, layer.shared, good_router, gate, 0)),
        ("K above E", f"K = {E + 1} routed experts exceeds E = {E}",
         lambda: ext.forward_router(x, layer.routed, layer.shared, good_router, gate, E + 1)),
    ]


@pytest.mark.parametrize("index", range(3))
def test_router_bad_input_rejected(ext, index):
    name, needle, fn = _router_reject_cases(ext)[index]
    _expect(name, needle, fn)


def test_out_of_range_id_sets_device_flag(ext):
    """Out-of-range ids are checked on the device (no host sync): the forward runs and the flag is set."""
    for bad, fn in _device_flag_cases(ext):
        ext.moe_error(True)
        fn()
        assert ext.moe_error(True), f"id {bad}: device-side flag not set"


def main():
    from load_ext import load_ext
    ext = load_ext()
    for name, needle, fn in _reject_cases(ext):
        print(f"{name}: rejected: {_expect(name, needle, fn)}")
    for name, needle, fn in _router_reject_cases(ext):
        print(f"{name}: rejected: {_expect(name, needle, fn)}")
    for bad, fn in _device_flag_cases(ext):
        ext.moe_error(True)
        fn()
        assert ext.moe_error(True), f"id {bad}: device-side flag not set"
        print(f"id {bad}: device-side flag set, forward ran")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
