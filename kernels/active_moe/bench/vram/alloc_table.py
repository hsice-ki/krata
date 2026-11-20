"""Table of the cudaMalloc calls in the engine's load() (issue #82), from a STRATA_VRAM_TRACE=1 engine log.

    python bench/vram/alloc_table.py ENGINE_LOG

Reads the "strata-q36 alloc: req N added M at FILE:LINE label L" lines the traced build prints (one per cudaMalloc
in load()) and the "strata-q36 vram:" checkpoints. "req" is the size asked for, "added" is the device memory the
call added (cudaMemGetInfo before and after), so the 2 MiB allocation granularity is in "added". The groups are
roles of the tensors: a GGUF-layout copy with a packed twin (read by prefill), the packed decode copy (read by
decode), a GGUF copy without a twin, token_embd, the router (f32), the router copy with the shared gate row, and
the small tensors. The table total must equal the checkpoint delta (start to weights loaded).
"""
import re
import sys
from collections import OrderedDict

MIB = 1 << 20
ALLOC = re.compile(r"alloc: req (\d+) added (\d+) at \S+:(\d+) label (.*)$")
CHECK = re.compile(r"vram: (start|weights loaded)\s+used\s+([\d.]+) MiB")


def role(label, packed_of):
    if label.startswith("packed copy of "):
        return "B packed decode copy (decode reads it, prefill never)"
    if label.endswith("(router_ext)"):
        return "F router_ext (decode copy of the router plus the shared gate row)"
    if label == "token_embd.weight":
        return "E token_embd.weight (both phases)"
    if label in packed_of:
        return "A GGUF-layout copy with a packed twin (prefill reads it)"
    if label.endswith("ffn_gate_inp.weight"):
        return "F router f32 (prefill; decode without the fused gate)"
    if re.search(r"\.(ffn_(gate|up|down)_shexp|attn_k|attn_v)\.weight$", label):
        return "C GGUF-layout copy without a twin (both phases)"
    return "G small tensors (norms, SSM f32, biases)"


def main(path):
    rows, checks = [], {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ALLOC.search(line)
            if m:
                rows.append((int(m.group(1)), int(m.group(2)), m.group(4).strip()))
            c = CHECK.search(line)
            if c:
                checks[c.group(1)] = float(c.group(2))
    packed_of = {lab[len("packed copy of "):] for _, _, lab in rows if lab.startswith("packed copy of ")}
    groups = OrderedDict()
    for req, added, lab in rows:
        g = groups.setdefault(role(lab, packed_of), [0, 0, 0])
        g[0] += 1
        g[1] += req
        g[2] += added
    print(f"{'role':72s} {'n':>4s} {'req MiB':>10s} {'device MiB':>11s} {'round MiB':>10s}")
    for key in sorted(groups):
        n, req, added = groups[key]
        print(f"{key:72s} {n:4d} {req / MIB:10.2f} {added / MIB:11.2f} {(added - req) / MIB:10.2f}")
    req_all = sum(r for r, _, _ in rows)
    add_all = sum(a for _, a, _ in rows)
    print(f"{'TOTAL':72s} {len(rows):4d} {req_all / MIB:10.2f} {add_all / MIB:11.2f} {(add_all - req_all) / MIB:10.2f}")
    if "start" in checks and "weights loaded" in checks:
        delta = checks["weights loaded"] - checks["start"]
        diff = add_all / MIB - delta
        print(f"checkpoint delta (start to weights loaded): {delta:.2f} MiB; table minus delta: {diff:.2f} MiB")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip())
    sys.exit(main(sys.argv[1]))
