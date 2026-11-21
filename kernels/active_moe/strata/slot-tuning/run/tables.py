"""Markdown tables of slot_tuning.md from the evidence JSON: python tables.py ../evidence"""
import glob
import json
import os
import sys

E = sys.argv[1]


def chat(name):
    d = json.load(open(f"{E}/{name}.json"))

    def agg(r):
        t = [x for x in d["chat"] if x["round"] == r and x["reply_tokens"] >= 100]
        return sum(x["reply_tokens"] for x in t) / sum((x["reply_tokens"] - 1) / x["tok_s"] for x in t)
    return agg(1), agg(2), d["bench"]["decode_tok_s"], d["hit_pct"], d["slot_replacements"], d["vram_free_mib"]


print("| run | chat r1 | chat r2 | decode after chat | hit % | replacements | VRAM free MiB |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for n in ("base-chat", "base-chat2", "cap32", "cap128", "cap512", "cap2048", "cap8rr", "cap16rr", "cap32rr", "cap64rr", "cap128rr", "cap128rr-2",
          "cap256rr", "cap512rr", "e16s64rr", "v2.0", "v2.5", "v3.0b", "v3.25", "v4.0", "s23", "s25"):
    if os.path.exists(f"{E}/{n}.json"):
        a = chat(n)
        print(f"| {n} | {a[0]:.1f} | {a[1]:.1f} | {a[2]:.1f} | {a[3]:.1f} | {a[4]} | {a[5]} |")
print()
for f in sorted(glob.glob(f"{E}/curve*.json")):
    d = json.load(open(f))
    print(os.path.basename(f), d["hit_pct"], d["slot_replacements"], {k: (v["tok_s"], v["windows"][:3]) for k, v in d["curve"].items()})
print()
for p in sorted(glob.glob(f"{E}/c2*-*")) + sorted(glob.glob(f"{E}/g25-*")):
    print(os.path.basename(p), open(f"{p}/summary.txt").read().splitlines()[1:3] if os.path.exists(f"{p}/summary.txt") else open(f"{p}/paired.txt").read().splitlines()[-3:-1])
