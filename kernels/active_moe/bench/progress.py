"""Progress log for the RTX 3050 / Qwen3.6-35B-A3B-UD-Q4_K_XL goal.

Every benchmark that changes a number appends one line to bench/history.jsonl, then results.md regenerates its
"Progress" tables from the log (the change against the previous point of the same series; a drop of more than 2% is
flagged as a regression).

  python bench/progress.py add series=kernel-moe change="PR #60 batched prefill" commit=abc1234 \
      scope=moe decode_tok_s=157.7 decode_ms=6.34 prefill_tok_s=2400 kernel_ms=5.72 pct_peak=58.3 note="..."
  python bench/progress.py render
"""
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE / "history.jsonl"
RESULTS = HERE.parent / "results.md"
START, END = "<!-- progress:start -->", "<!-- progress:end -->"
FLOATS = ("decode_tok_s", "decode_ms", "prefill_tok_s", "kernel_ms", "pct_peak")
REGRESSION = 0.02  # fraction


def load():
    return [json.loads(line) for line in HISTORY.read_text().splitlines() if line.strip()]


def add(fields):
    row = {"date": str(date.today()), **fields}
    label = (row["date"], row.get("series"), row.get("change"))
    if any((r["date"], r.get("series"), r.get("change")) == label for r in load()):
        raise SystemExit(f"a row with the same date, series and change exists: {label}; make the change text unique")
    for k in FLOATS:
        if k in row:
            row[k] = float(row[k])
    with HISTORY.open("a") as f:
        f.write(json.dumps(row) + "\n")


def delta(new, old, higher_is_better=True):
    if new is None or old is None or old == 0:
        return "", False
    d = (new - old) / old
    worse = d < -REGRESSION if higher_is_better else d > REGRESSION
    return f"{d:+.1%}", worse


def table(rows, cols):
    """cols: (header, key, higher_is_better or None for text). Adds the change against the series' previous row."""
    last, out = {}, [f"| Date | Change | Commit | {' | '.join(c[0] for c in cols)} | Note |",
                     "| --- | --- | --- | " + " | ".join("---:" if c[2] is not None else "---" for c in cols) + " | --- |"]
    for r in rows:
        prev, cells, flag = last.get(r["series"]), [], False
        for _, key, hib in cols:
            v = r.get(key)
            cell = "" if v is None else (f"{v:g}" if hib is not None else str(v))
            if hib is not None and prev is not None and key in ("decode_tok_s", "prefill_tok_s"):
                d, worse = delta(v, prev.get(key), hib)
                cell += f" ({d})" if d else ""
                flag = flag or worse
            cells.append(cell)
        note = ("**REGRESSION** " if flag else "") + r.get("note", "")
        out.append(f"| {r['date']} | {r['change']} | {r.get('commit', '')} | {' | '.join(cells)} | {note} |")
        last[r["series"]] = r
    return "\n".join(out)


def render_text():
    rows = load()
    whole = [r for r in rows if r.get("scope") == "whole"]
    moe = [r for r in rows if r.get("scope") == "moe"]
    return "\n".join([
        START,
        "### Whole model, RTX 3050, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`",
        "",
        "The goal: make this number as high as possible. Each row is one benchmark; the bracket is the change against",
        "the previous row of the same engine and setup. Rows with different run counts or Strata builds are not",
        "directly comparable; see the note on each.",
        "",
        table(whole, [("Engine and setup", "series", None), ("Decode tok/s", "decode_tok_s", True),
                      ("Prefill tok/s", "prefill_tok_s", True)]),
        "",
        "### MoE block only (the fused kernel, 40 layers, router included)",
        "",
        "Not a whole-model speed: attention and the output head are not included.",
        "",
        table(moe, [("Series", "series", None), ("Decode ms/token", "decode_ms", False),
                    ("Decode tok/s", "decode_tok_s", True), ("Prefill tok/s", "prefill_tok_s", True),
                    ("Kernel alone ms", "kernel_ms", False), ("% of bandwidth peak", "pct_peak", True)]),
        END])


def render():
    text = RESULTS.read_text()
    block = render_text()
    if START in text:
        a, b = text.index(START), text.index(END) + len(END)
        text = text[:a] + block + text[b:]
    else:
        marker = "## Setup"
        text = text.replace(marker, "## Progress\n\n" + block + "\n\n" + marker, 1)
    RESULTS.write_text(text)


def main(argv):
    if argv[:1] == ["add"]:
        add(dict(a.split("=", 1) for a in argv[1:]))
        render()
    elif argv[:1] == ["render"]:
        render()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
