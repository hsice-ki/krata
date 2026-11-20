"""Paired A/B benchmark of two engine settings in one GPU session (Linux, one socket).

    python bench/paired.py --baseline "<server cmd A>" --variant "<server cmd B>" \\
        --ready-url http://127.0.0.1:8150/v1/models --label-a mtp1 --label-b mtp0 --decode-only [--log]

Order A1, B, A2. Each engine start with its benchmark is one managed.run (owner, teardown, timeline). All three
run under one GPU lock, held from the first gate to the last; managed.run takes no lock of its own in this case.
The host gate (hostgate.check) runs before A1 and after A2.

A pair is UNRELIABLE when a gate is invalid, when a run did not produce a result, or when the baseline drift
|A1 - A2| / A1 is above DRIFT_LIMIT (2%) for decode or prefill. The variant difference is
(B - mean(A1, A2)) / mean(A1, A2) in percent. The default protocol is the fast one: 1 run, no warm-up
(--warmup and --runs N change that; --decode-only and --prefill-only pick the tests; --prefill-tokens N scales the prompt).

--log appends one progress row per run through bench/progress.py (series "<label> (node 0)", the protocol in the note).
Exit code: 0 reliable, 1 unreliable or a run failed, 5 when the GPU lock was not free.
"""
import argparse
import contextlib
import json
import shlex
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_server  # noqa: E402  (protocol_name)
import hostgate  # noqa: E402
import managed  # noqa: E402  (needs fcntl and /proc: Linux)
import progress  # noqa: E402

DRIFT_LIMIT = 0.02  # fraction; a baseline whose two runs differ by more is not a reliable comparison
METRICS = ("decode_tok_s", "prefill_tok_s")
ORDER = (("A1", "a"), ("B", "b"), ("A2", "a"))
BENCH = HERE / "bench_server.py"


def compare(a1, b, a2, gate_before, gate_after, drift_limit=DRIFT_LIMIT):
    """Report math. a1, b, a2 are bench results (dicts) or None when that run produced no result."""
    reasons, metrics = [], {}
    for name, res in (("A1", a1), ("B", b), ("A2", a2)):
        if res is None:
            reasons.append(f"{name} did not produce a result")
    if a1 is not None and b is not None and a2 is not None:
        for key in METRICS:
            x1, xb, x2 = a1.get(key), b.get(key), a2.get(key)
            if x1 is None or xb is None or x2 is None:
                metrics[key] = None  # this test was not run (decode-only or prefill-only)
                continue
            mean = (x1 + x2) / 2
            drift = abs(x1 - x2) / x1 if x1 else float("inf")
            metrics[key] = {"a1": x1, "b": xb, "a2": x2, "mean_a": mean, "drift": drift,
                            "diff_pct": (xb - mean) / mean * 100 if mean else None}
            if drift > drift_limit:
                reasons.append(f"{key} drift {drift:.2%} is above {drift_limit:.0%}")
    for name, gate in (("before A1", gate_before), ("after A2", gate_after)):
        if not gate["valid"]:
            reasons.append(f"host gate {name} invalid: " + "; ".join(gate["reasons"]))
    return {"reliable": not reasons, "reasons": reasons, "metrics": metrics}


def log_rows(runs, protocol, reliable, commit=""):
    """One progress row per run that produced a result: the series is the setting, the note has the protocol."""
    rows = []
    for r in runs:
        b = r.get("bench")
        if not b:
            continue
        row = {"series": f"{r['label']} (node 0)", "change": f"paired {r['name']}", "commit": commit,
               "scope": "whole",
               "note": f"protocol: {protocol}; paired A-B-A, " + ("reliable" if reliable else "UNRELIABLE")}
        row.update({k: b[k] for k in METRICS if b.get(k) is not None})
        rows.append(row)
    return rows


def _one(outdir, name, label, server, bench_url, bench_flags, bench_script, ready_url, ready_timeout, timeout, grace):
    js = Path(outdir) / f"{name}.json"
    bench = [sys.executable, str(bench_script), bench_url, label, *bench_flags, "--out", str(js)]
    code = managed.run(bench, server=shlex.split(server), ready_url=ready_url, ready_timeout=ready_timeout,
                       lock_path=None, timeout=timeout, grace=grace, run_id=uuid.uuid4().hex[:12],
                       server_log=str(Path(outdir) / f"{name}.server.log"),
                       timeline=str(Path(outdir) / f"{name}.timeline"))
    bench_res = None
    if code == 0 and js.exists():
        bench_res = json.loads(js.read_text())
    return {"name": name, "label": label, "exit": code, "ok": bench_res is not None, "bench": bench_res}


def run_pair(baseline, variant, ready_url, bench_url, label_a, label_b, bench_flags, outdir, *,
             gate=hostgate.check, bench_script=BENCH, lock_path="/tmp/krata-gpu0.lock", lock_wait=600,
             timeout=900, ready_timeout=300, grace=30):
    """Runs A1, B, A2 and returns the report. Raises managed.LockTimeout when the GPU lock is not free."""
    Path(outdir).mkdir(parents=True, exist_ok=True)
    runs = []
    with (managed.gpu_lock(lock_path, lock_wait) if lock_path else contextlib.nullcontext()):
        gate_before = gate()
        for name, role in ORDER:
            label = label_a if role == "a" else label_b
            server = baseline if role == "a" else variant
            runs.append(_one(outdir, name, label, server, bench_url, bench_flags, bench_script, ready_url,
                             ready_timeout, timeout, grace))
            if not runs[-1]["ok"]:
                break  # a failed start is torn down already; the rest of the pair would compare nothing
        gate_after = gate()
    by = {r["name"]: r["bench"] for r in runs}
    rep = compare(by.get("A1"), by.get("B"), by.get("A2"), gate_before, gate_after)
    protocol = next((r["bench"]["protocol"] for r in runs if r["bench"]), "")
    rep.update({"protocol": protocol, "label_a": label_a, "label_b": label_b, "runs": [
        {k: v for k, v in r.items() if k != "bench"} for r in runs],
        "gate_before": gate_before, "gate_after": gate_after})
    rep["_runs"] = runs  # for the progress rows; not written to the report file
    return rep


def render(rep):
    lines = [f"protocol: {rep['protocol']}", f"A = {rep['label_a']}, B = {rep['label_b']}, order A1 B A2",
             f"{'metric':<14}{'A1':>10}{'B':>10}{'A2':>10}{'drift':>9}{'B vs mean(A)':>15}"]
    for key in METRICS:
        m = rep["metrics"].get(key)
        if m:
            diff = "n/a" if m["diff_pct"] is None else f"{m['diff_pct']:+.2f}%"
            lines.append(f"{key:<14}{m['a1']:>10.2f}{m['b']:>10.2f}{m['a2']:>10.2f}{m['drift']:>8.2%}{diff:>15}")
    lines.append("verdict: " + ("RELIABLE" if rep["reliable"] else "UNRELIABLE: " + "; ".join(rep["reasons"])))
    return "\n".join(lines)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--baseline", required=True, help="server command for A (quoted)")
    a.add_argument("--variant", required=True, help="server command for B (quoted)")
    a.add_argument("--ready-url", required=True, help="URL that answers when the engine is ready")
    a.add_argument("--url", help="benchmark URL (default: scheme and host of --ready-url)")
    a.add_argument("--label-a", default="baseline")
    a.add_argument("--label-b", default="variant")
    a.add_argument("--runs", type=int, default=1)
    a.add_argument("--warmup", action="store_true", help="warm-up requests on (the fast protocol has none)")
    a.add_argument("--decode-only", action="store_true")
    a.add_argument("--prefill-only", action="store_true")
    a.add_argument("--prefill-tokens", type=int)
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--lock-wait", type=float, default=600)
    a.add_argument("--timeout", type=float, default=900, help="seconds for each benchmark")
    a.add_argument("--ready-timeout", type=float, default=300)
    a.add_argument("--grace", type=float, default=30)
    a.add_argument("--outdir", help="JSON, logs and timelines of the runs (default: a new temp folder)")
    a.add_argument("--bench-script", default=str(BENCH))
    a.add_argument("--log", action="store_true", help="append progress rows (bench/progress.py add)")
    a.add_argument("--commit", default="", help="commit of the engine build, for the progress rows")
    n = a.parse_args(argv)
    if n.decode_only and n.prefill_only:
        a.error("--decode-only and --prefill-only exclude each other")
    bench_url = n.url or _root(n.ready_url)
    flags = ["--runs", str(n.runs)] + ([] if n.warmup else ["--no-warmup"])
    flags += ["--decode-only"] if n.decode_only else (["--prefill-only"] if n.prefill_only else [])
    flags += ["--prefill-tokens", str(n.prefill_tokens)] if n.prefill_tokens else []
    outdir = n.outdir or tempfile.mkdtemp(prefix=f"krata-paired-{datetime.now():%Y%m%d-%H%M%S}-")
    t0 = time.time()
    try:
        rep = run_pair(n.baseline, n.variant, n.ready_url, bench_url, n.label_a, n.label_b, flags, outdir,
                       bench_script=n.bench_script, lock_path=f"/tmp/krata-gpu{n.gpu}.lock",
                       lock_wait=n.lock_wait, timeout=n.timeout, ready_timeout=n.ready_timeout, grace=n.grace)
    except managed.LockTimeout as e:
        print(f"paired: {e}", file=sys.stderr)
        return 5
    rep["wall_s"] = round(time.time() - t0, 1)
    rep["protocol"] = rep["protocol"] or bench_server.protocol_name(n.runs, n.warmup, n.decode_only, n.prefill_only,
                                                                    n.prefill_tokens)
    if n.log:
        for row in log_rows(rep["_runs"], rep["protocol"], rep["reliable"], n.commit):
            progress.add(row)
        progress.render()
    rep.pop("_runs")
    Path(outdir, "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(render(rep))
    print(f"wall: {rep['wall_s']} s, report: {Path(outdir, 'report.json')}")
    return 0 if rep["reliable"] else 1


def _root(url):
    """scheme://host:port of a URL."""
    s = urlsplit(url)
    return f"{s.scheme}://{s.netloc}"


if __name__ == "__main__":
    sys.exit(main())
