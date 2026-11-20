#!/bin/sh
# usage: serve_one.sh <binary> <label> <STRATA_Q36_ACTIVE_MOE value> <port>. Run under flock /tmp/krata-gpu0.lock.
BIN=$1; LABEL=$2; FLAG=$3; PORT=$4
W=$HOME/krata-work/strata-prototype
PY=$W/venv-strata/bin/python
ROOT=$W/Strata/terminal
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export STRATA_Q36_ACTIVE_MOE=$FLAG
"$PY" - "$BIN" "$PORT" "$W/engine-$LABEL.log" "$W/cfg-$LABEL.json" <<'PYCFG' || exit 1
import json, os, sys
bin_, port, log, cfg = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = bin_; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"]
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
cd "$ROOT" || exit 1
"$PY" serve/server.py --engine strata --config "$W/cfg-$LABEL.json" --port "$PORT" > "$W/server-$LABEL.out" 2>&1 &
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 300 ]; then echo "not ready in 10 min"; kill $SPID; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "server exited early"; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s"
"$PY" "$W/greedy.py" "http://127.0.0.1:$PORT" > "$W/greedy-$LABEL.txt" 2> "$W/greedy-$LABEL.err"
"$PY" "$W/bench_server.py" "http://127.0.0.1:$PORT" "strata-$LABEL" > "$W/bench-$LABEL.json" 2> "$W/bench-$LABEL.err"
echo "bench rc=$?"
kill $SPID 2>/dev/null; sleep 5
pkill -f "$BIN --serve" 2>/dev/null; sleep 3; pkill -9 -f "$BIN --serve" 2>/dev/null
echo "stopped"
