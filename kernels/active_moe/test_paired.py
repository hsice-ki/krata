"""CPU-only checks for bench/paired.py and the fast-protocol flags of bench/bench_server.py.

The engines and the benchmark are fakes written to tmp_path (a tiny HTTP server, and a script that writes the
result JSON), and the host gate is injected, so no GPU is needed. Linux only (managed.py needs /proc and fcntl).
"""
import json
import shlex
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).parent / "bench"
sys.path.insert(0, str(BENCH))
import bench_server  # noqa: E402

paired = pytest.importorskip("paired", reason="needs fcntl and /proc (Linux)")
managed = paired.managed

PY = sys.executable

FAKE_SERVER = '''
import http.server, json, os, sys, time
tag, port, pidfile, order, mode = sys.argv[1:6]
open(pidfile, "w").write(str(os.getpid()))
with open(order, "a") as f:
    f.write(f"start {tag}\\n")
if mode == "hang":  # never listens, so the start is not ready
    time.sleep(300)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": tag}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), H).serve_forever()
'''

FAKE_BENCH = '''
import json, os, sys
label, out = sys.argv[2], sys.argv[sys.argv.index("--out") + 1]
order = os.environ["FAKE_ORDER"]
with open(order, "a") as f:
    f.write(f"bench {label}\\n")
n = sum(1 for line in open(order) if line == f"bench {label}\\n") - 1  # which call of this label this is
dec, pre = json.loads(os.environ["FAKE_DEC"]), json.loads(os.environ["FAKE_PRE"])
json.dump({"engine": label, "protocol": "runs=1 warmup=off decode-only", "decode_tok_s": dec[label][n],
           "prefill_tok_s": pre[label][n] if label in pre else None}, open(out, "w"))
'''


def ok_gate():
    return {"valid": True, "reasons": []}


def bad_gate(why="foreign CPU 2.00 cores, above 1.5"):
    return {"valid": False, "reasons": [why]}


def bench_result(decode, prefill=None):
    return {"decode_tok_s": decode, "prefill_tok_s": prefill}


# ---- report math (pure) -------------------------------------------------------------------------------------------

def test_protocol_name_and_flags():
    assert bench_server.protocol_name(1, False, decode_only=True) == "runs=1 warmup=off decode-only"
    assert bench_server.protocol_name(7, True) == "runs=7 warmup=on"
    assert bench_server.protocol_name(1, False, prefill_only=True, prefill_tokens=512) == \
        "runs=1 warmup=off prefill-only prefill-tokens=512"
    a = bench_server.parse(["http://h:1", "lab", "--runs", "1", "--no-warmup", "--decode-only", "--out", "x.json"])
    assert (a.runs, a.no_warmup, a.decode_only, a.prefill_only, a.out) == (1, True, True, False, "x.json")
    assert bench_server.parse(["u", "l"]).runs == 7  # default unchanged
    assert bench_server.prefill_repeats(None) == bench_server.PREFILL_REPEATS
    assert bench_server.prefill_repeats(512) == 12  # about 512 tokens at about 44 tokens per paragraph


def test_compare_math_and_the_difference_against_the_mean_of_a():
    rep = paired.compare(bench_result(100.0, 200.0), bench_result(90.0, 180.0), bench_result(100.5, 200.4),
                         ok_gate(), ok_gate())
    assert rep["reliable"] is True and rep["reasons"] == []
    dec = rep["metrics"]["decode_tok_s"]
    mean = (100.0 + 100.5) / 2
    assert dec["drift"] == pytest.approx(0.5 / 100.0)
    assert dec["diff_pct"] == pytest.approx((90.0 - mean) / mean * 100)
    assert rep["metrics"]["prefill_tok_s"]["diff_pct"] == pytest.approx((180.0 - 200.2) / 200.2 * 100)


def test_drift_above_two_percent_makes_the_pair_unreliable_and_exactly_two_does_not():
    over = paired.compare(bench_result(100.0), bench_result(90.0), bench_result(97.0), ok_gate(), ok_gate())
    assert over["reliable"] is False
    assert any("decode_tok_s drift 3.00%" in r for r in over["reasons"])
    at = paired.compare(bench_result(100.0), bench_result(90.0), bench_result(98.0), ok_gate(), ok_gate())
    assert at["reliable"] is True  # 2% exactly is not above the limit


def test_invalid_gate_before_or_after_makes_the_pair_unreliable():
    rep = paired.compare(bench_result(100.0), bench_result(90.0), bench_result(100.0), bad_gate(), ok_gate())
    assert rep["reliable"] is False and "host gate before A1 invalid" in rep["reasons"][0]
    rep = paired.compare(bench_result(100.0), bench_result(90.0), bench_result(100.0), ok_gate(), bad_gate())
    assert rep["reliable"] is False and "host gate after A2 invalid" in rep["reasons"][0]


def test_decode_only_has_no_prefill_metric_and_a_missing_run_is_a_reason():
    rep = paired.compare(bench_result(100.0), bench_result(90.0), bench_result(100.0), ok_gate(), ok_gate())
    assert rep["metrics"]["prefill_tok_s"] is None and rep["reliable"] is True
    rep = paired.compare(bench_result(100.0), None, bench_result(100.0), ok_gate(), ok_gate())
    assert rep["reliable"] is False and "B did not produce a result" in rep["reasons"]


def test_progress_rows_one_per_run_with_the_protocol_in_the_note():
    runs = [{"name": "A1", "label": "mtp1", "bench": {"decode_tok_s": 32.6, "prefill_tok_s": None}},
            {"name": "B", "label": "mtp0", "bench": {"decode_tok_s": 27.0, "prefill_tok_s": None}},
            {"name": "A2", "label": "mtp1", "bench": {"decode_tok_s": 32.5, "prefill_tok_s": None}}]
    rows = paired.log_rows(runs, "runs=1 warmup=off decode-only", True, "abc1234")
    assert [r["change"] for r in rows] == ["paired A1", "paired B", "paired A2"]
    assert rows[1]["series"] == "mtp0 (node 0)" and rows[1]["decode_tok_s"] == 27.0
    assert all("protocol: runs=1 warmup=off decode-only" in r["note"] and r["commit"] == "abc1234" for r in rows)
    assert "prefill_tok_s" not in rows[0]


# ---- the runner with fake engines and a fake benchmark ------------------------------------------------------------

@pytest.fixture
def fakes(tmp_path, monkeypatch):
    order = tmp_path / "order.txt"
    order.touch()
    (tmp_path / "server.py").write_text(FAKE_SERVER)
    (tmp_path / "bench.py").write_text(FAKE_BENCH)
    monkeypatch.setenv("FAKE_ORDER", str(order))
    return tmp_path, order


def server_cmd(tmp_path, tag, port, mode="ok"):
    pidfile = tmp_path / f"{tag}-{mode}.pid"
    return shlex.join([PY, str(tmp_path / "server.py"), tag, str(port), str(pidfile),
                       str(tmp_path / "order.txt"), mode]), pidfile


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_fake_pair(tmp_path, monkeypatch, dec, pre, variant_mode="ok", gates=None, ready_timeout=20):
    monkeypatch.setenv("FAKE_DEC", json.dumps(dec))
    monkeypatch.setenv("FAKE_PRE", json.dumps(pre))
    port = free_port()  # the engines run one after the other, so one port serves both
    base, _ = server_cmd(tmp_path, "A", port)
    var, var_pidfile = server_cmd(tmp_path, "B", port, variant_mode)
    gate_seq = list(gates or [ok_gate(), ok_gate()])
    rep = paired.run_pair(base, var, f"http://127.0.0.1:{port}/v1/models", f"http://127.0.0.1:{port}",
                          "mtp1", "mtp0", ["--runs", "1", "--no-warmup", "--decode-only"], tmp_path / "out",
                          gate=lambda: gate_seq.pop(0), bench_script=tmp_path / "bench.py", lock_path=None,
                          ready_timeout=ready_timeout, grace=2)
    return rep, var_pidfile


def events(order):
    return [line.strip() for line in order.read_text().splitlines()]


def test_order_is_A_B_A_and_the_report_has_the_math(fakes, monkeypatch):
    tmp_path, order = fakes
    rep, _ = run_fake_pair(tmp_path, monkeypatch, dec={"mtp1": [100.0, 100.5], "mtp0": [90.0]},
                           pre={"mtp1": [200.0, 200.4], "mtp0": [180.0]})
    assert events(order) == ["start A", "bench mtp1", "start B", "bench mtp0", "start A", "bench mtp1"]
    assert rep["reliable"] is True
    mean = (100.0 + 100.5) / 2
    assert rep["metrics"]["decode_tok_s"]["diff_pct"] == pytest.approx((90.0 - mean) / mean * 100)
    assert [r["name"] for r in rep["runs"]] == ["A1", "B", "A2"] and all(r["exit"] == 0 for r in rep["runs"])
    assert rep["protocol"] == "runs=1 warmup=off decode-only"
    assert (tmp_path / "out" / "A1.json").exists() and (tmp_path / "out" / "B.timeline").exists()


def test_drift_between_the_two_baseline_runs_is_flagged(fakes, monkeypatch):
    tmp_path, _ = fakes
    rep, _ = run_fake_pair(tmp_path, monkeypatch, dec={"mtp1": [100.0, 96.0], "mtp0": [90.0]}, pre={})
    assert rep["reliable"] is False
    assert any("decode_tok_s drift 4.00%" in r for r in rep["reasons"])


def test_invalid_host_gate_makes_the_pair_unreliable_but_still_runs(fakes, monkeypatch):
    tmp_path, order = fakes
    rep, _ = run_fake_pair(tmp_path, monkeypatch, dec={"mtp1": [100.0, 100.0], "mtp0": [90.0]}, pre={},
                           gates=[bad_gate(), ok_gate()])
    assert rep["reliable"] is False
    assert any("host gate before A1 invalid" in r for r in rep["reasons"])
    assert len(events(order)) == 6


def test_failed_variant_start_is_torn_down_and_stops_the_pair(fakes, monkeypatch):
    tmp_path, order = fakes
    rep, var_pidfile = run_fake_pair(tmp_path, monkeypatch, dec={"mtp1": [100.0, 100.0], "mtp0": [90.0]}, pre={},
                                     variant_mode="hang", ready_timeout=1)
    assert [r["exit"] for r in rep["runs"]] == [0, 4]  # A1 ran, B never became ready, A2 did not start
    assert events(order) == ["start A", "bench mtp1", "start B"]
    assert rep["reliable"] is False and "A2 did not produce a result" in rep["reasons"]
    assert rep["gate_after"]["valid"] is True  # the host is still checked after the failed pair
    stat = managed._stat(int(var_pidfile.read_text()))  # the variant's server did start (its pid file exists)
    assert stat is None or stat[0] == "Z"  # and it is gone
