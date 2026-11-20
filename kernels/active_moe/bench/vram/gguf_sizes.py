"""Sizes of named tensors in a GGUF file (header only). Usage: gguf_sizes.py FILE [substring ...]
Prints name, type id, dims and bytes for tensors whose name contains a substring (all if none given)."""
import struct
import sys

# ggml type id -> (block elements, block bytes) for the types this model uses
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 30: (1, 2)}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, t):
    if t in SCALAR:
        f.read(struct.calcsize("<" + SCALAR[t]))
    elif t == 8:
        read_str(f)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            skip_value(f, et)
    else:
        raise ValueError(f"unknown kv type {t}")


def main():
    path, subs = sys.argv[1], sys.argv[2:]
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            read_str(f)
            skip_value(f, struct.unpack("<I", f.read(4))[0])
        tot = 0
        for _ in range(n_t):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            typ = struct.unpack("<I", f.read(4))[0]
            f.read(8)
            elems = 1
            for d in dims:
                elems *= d
            be, bb = TYPES.get(typ, (1, 0))
            nbytes = elems // be * bb
            tot += nbytes
            if not subs or any(s in name for s in subs):
                print(f"{name}\ttype={typ}\tdims={'x'.join(map(str, dims))}\tbytes={nbytes}\tMiB={nbytes / 2**20:.1f}")
        print(f"total tensor bytes (types known): {tot / 2**30:.2f} GiB")


main()
