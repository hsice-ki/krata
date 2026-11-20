#!/bin/sh
# Whole-model decode of Strata (the unmodified source build, strata-unmod) on the RTX 3050, with two passes:
#   1. timers: STRATA_DECODE_TIMING=1, the engine's own per-window breakdown (CPU experts, PCIe, VRAM hits),
#      plus the bench (decode and prefill) and a greedy check.
#   2. nsys: the same server started through `nsys launch`, `nsys start` after it is ready, one 128-token decode,
#      `nsys stop`. The traced run is separate from the timed run.
# Run on the GPU host under the GPU lock:  flock /tmp/krata-gpu0.lock sh strata_profile.sh <bin> <out_dir>
# Uses the source tree's own front end (terminal/serve/server.py) and the launch record of preset q36-3050, as
# kernels/active_moe/strata/run/serve_one.sh does. Nothing is installed or stopped outside this script's server.
set -e
BIN=$1
OUT=$2
W=$HOME/krata-work/strata-prototype
PY=$W/venv-strata/bin/python
ROOT=$W/Strata/terminal
NSYS=$HOME/cuda-12.8/target-linux-x64/nsys
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-8097}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export STRATA_Q36_ACTIVE_MOE=0

write_cfg() {  # $1 = exe to run, $2 = label
"$PY" - "$1" "$PORT" "$OUT/engine-$2.log" "$OUT/cfg-$2.json" <<'PYCFG'
import json, os, sys
exe, port, log, cfg = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = exe; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"]
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
}

wait_ready() {  # $1 = server pid
  i=0
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    i=$((i+1))
    if [ $i -gt 300 ]; then echo "not ready in 10 min"; kill "$1" 2>/dev/null; exit 1; fi
    if ! kill -0 "$1" 2>/dev/null; then echo "server exited early"; exit 1; fi
    sleep 2
  done
  echo "ready after $((i*2)) s"
}

stop_engine() {  # $1 = binary path used by the engine
  pkill -u "$(id -u)" -f "$1 --serve" 2>/dev/null || true
  sleep 3
  pkill -9 -u "$(id -u)" -f "$1 --serve" 2>/dev/null || true
  sleep 2
}

# ---- pass 1: timers
write_cfg "$BIN" timers
export STRATA_DECODE_TIMING=1
cd "$ROOT"
"$PY" serve/server.py --engine strata --config "$OUT/cfg-timers.json" --port "$PORT" > "$OUT/server-timers.out" 2>&1 &
SPID=$!
wait_ready $SPID
"$PY" "$HERE/bench_server.py" "http://127.0.0.1:$PORT" strata-timers > "$OUT/bench-timers.json" 2> "$OUT/bench-timers.err" || true
"$PY" "$HERE/decode_once.py" "http://127.0.0.1:$PORT" 128 > "$OUT/decode_timers_once.json" || true
kill $SPID 2>/dev/null || true
stop_engine "$BIN"
unset STRATA_DECODE_TIMING

# ---- pass 2: nsys around one decode
WRAP=$OUT/nsys-wrap.sh
cat > "$WRAP" <<EOF
#!/bin/sh
exec "$NSYS" profile --trace=cuda,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none --duration=90 --force-overwrite=true -o "$OUT/strata_decode" "$BIN" "\$@"
EOF
chmod +x "$WRAP"
write_cfg "$WRAP" nsys
export STRATA_DECODE_TIMING=1
cd "$ROOT"
"$PY" serve/server.py --engine strata --config "$OUT/cfg-nsys.json" --port "$PORT" > "$OUT/server-nsys.out" 2>&1 &
SPID=$!
wait_ready $SPID
"$PY" "$HERE/decode_once.py" "http://127.0.0.1:$PORT" 128 > "$OUT/decode_nsys.json" || true
# nsys ends the window by itself (--duration) and then stops the engine; wait for it so the report is written
i=0
while pgrep -u "$(id -u)" -f "strata_decode" > /dev/null 2>&1 && [ $i -lt 240 ]; do i=$((i+1)); sleep 1; done
kill $SPID 2>/dev/null || true
wait $SPID 2>/dev/null || true
pkill -9 -u "$(id -u)" -f "$BIN --serve" 2>/dev/null || true
echo "done $OUT"
