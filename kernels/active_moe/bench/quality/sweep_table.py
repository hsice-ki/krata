"""Table of the slot sweep from the folders sweep_point.sh wrote: python sweep_table.py OUTDIR LABEL [LABEL ...]

Per point: slots per layer (placement line of the B engine log), VRAM free after load, decode tok/s of A (mean of A1, A2),
B and the difference, pair verdict, hit rate and slot replacements per decoded token (step 1 counters minus the prompt-only
counters of step 2), prefill tok/s.
"""
import json
import re
import sys
from pathlib import Path

TOKENS = 256  # tokens decoded by the decode test


def main(out, *labels):
    print("| point | slots per layer | VRAM free (MiB) | decode A (tok/s) | decode B (tok/s) | B vs A | pair | decode hit rate | "
          "replacements per token | prefill (tok/s) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for lab in labels:
        d = Path(out) / lab
        rep = json.load(open(d / "report.json"))
        m = rep["metrics"]["decode_tok_s"]
        b = json.load(open(d / "B.json"))
        p = json.load(open(d / "prompt.json"))
        f = json.load(open(d / "prefill.json"))
        slots = re.findall(r"hybrid experts: (\d+) of 256", (d / "engine-B.log").read_text(errors="replace"))[-1]
        dg, dc = b["gpu_entries"] - p["gpu_entries"], b["cpu_entries"] - p["cpu_entries"]
        hit = 100.0 * dg / (dg + dc)
        rep_tok = (b["slot_replacements"] - p["slot_replacements"]) / TOKENS
        print(f"| {lab} | {slots} | {b['vram_free_mib']} | {m['mean_a']:.2f} | {m['b']:.2f} | {m['diff_pct']:+.1f}% | "
              f"{'reliable' if rep['reliable'] else 'UNRELIABLE'} | {hit:.1f}% | {rep_tok:.2f} | {f['prefill_tok_s']} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
