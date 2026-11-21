"""CPU-only checks for bench/progress.py: change against the previous row, and the regression flag."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "bench"))
import progress  # noqa: E402


def test_delta_direction_and_threshold():
    assert progress.delta(110, 100) == ("+10.0%", False)
    assert progress.delta(97, 100) == ("-3.0%", True)       # higher is better: 3% drop is a regression
    assert progress.delta(99, 100) == ("-1.0%", False)       # inside the 2% band
    assert progress.delta(10.5, 10, higher_is_better=False) == ("+5.0%", True)  # lower is better: slower is worse
    assert progress.delta(None, 10) == ("", False)


def test_table_flags_regression_per_series():
    rows = [dict(date="d", series="a", change="x", decode_tok_s=100.0),
            dict(date="d", series="b", change="y", decode_tok_s=50.0),
            dict(date="d", series="a", change="z", decode_tok_s=90.0)]
    text = progress.table(rows, [("S", "series", None), ("Decode", "decode_tok_s", True)])
    lines = text.splitlines()
    assert "REGRESSION" not in lines[2] and "REGRESSION" not in lines[3]  # first row of each series
    assert "(-10.0%)" in lines[4] and "REGRESSION" in lines[4]


def test_history_labels_are_unique():
    rows = progress.load()
    labels = [(r["date"], r.get("series"), r.get("change")) for r in rows]
    assert len(labels) == len(set(labels)), "repeated (date, series, change) rows in bench/history.jsonl"
    assert len({json.dumps(r, sort_keys=True) for r in rows}) == len(rows), "exact duplicate rows"
