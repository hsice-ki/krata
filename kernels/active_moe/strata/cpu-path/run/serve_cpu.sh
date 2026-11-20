#!/bin/sh
# usage: serve_cpu.sh <binary> <label> <port> [env assignments...]
# Starts one engine from the own build, runs greedy + 7-run bench, stops it. Run under: timeout S flock -w 120 /tmp/krata-gpu0.lock
BIN=$1; LABEL=$2; PORT=$3; shift 3
W=$HOME/krata-work/cpu-expert-path
OUT=$W/out
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
ROOT=$W/Strata/terminal
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
for kv in "$@"; do export "$kv"; done
"$PY" - "$BIN" "$PORT" "$OUT/engine-$LABEL.log" "$OUT/cfg-$LABEL.json" <<'PYCFG' || exit 1
import json, os, sys
bin_, port, log, cfg = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = bin_; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"]
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
echo "uptime: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
cd "$ROOT" || exit 1
"$PY" serve/server.py --engine strata --config "$OUT/cfg-$LABEL.json" --port "$PORT" > "$OUT/server-$LABEL.out" 2>&1 &
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 300 ]; then echo "not ready in 10 min"; kill $SPID; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "server exited early"; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s"
"$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy-$LABEL.txt" 2> "$OUT/greedy-$LABEL.err"
"$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy2-$LABEL.txt" 2> "$OUT/greedy2-$LABEL.err"
"$PY" "$W/bench/bench_server.py" "http://127.0.0.1:$PORT" "strata-$LABEL" > "$OUT/bench-$LABEL.json" 2> "$OUT/bench-$LABEL.err"
echo "bench rc=$?"
echo "uptime after: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
kill $SPID 2>/dev/null; sleep 5
pkill -f "$BIN --serve" 2>/dev/null; sleep 3; pkill -9 -f "$BIN --serve" 2>/dev/null
echo "stopped"
