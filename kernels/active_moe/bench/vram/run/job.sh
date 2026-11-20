#!/bin/sh
# usage: job.sh <label> <port> <binary> [engine args...]   (env vars are inherited: put them before the call)
# One Strata serve from the own build: greedy x2, 7-run bench, nvidia-smi probes. Run under:
#   timeout S flock -w 120 /tmp/krata-gpu0.lock timeout S ./job.sh ...
# Writes $OUT/bench-<label>.json, greedy-<label>-r1/r2.txt, engine-<label>.log, probe-<label>.txt, cfg-<label>.json.
L=$1; PORT=$2; EXE=$3; shift 3
W=$HOME/krata-work/vram-audit
OUT=$W/out
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
ROOT=$W/Strata/terminal
mkdir -p "$OUT"; rm -f "$OUT/$L.ok"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
EXTRA="$*"
"$PY" - "$EXE" "$PORT" "$OUT/engine-$L.log" "$OUT/cfg-$L.json" "$EXTRA" <<'PYCFG' || exit 1
import json, os, sys, shlex
exe, port, log, cfg, extra = sys.argv[1:6]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = exe; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"] + shlex.split(extra)
mtp = "--mtp" in shlex.split(extra)
c["drafting"] = "mtp" if mtp else "off"
c["mtp"] = mtp
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]), "drafting:", c["drafting"])
PYCFG
probe() { echo "== $1 $(date +%T)"; uptime; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,memory.total --format=csv,noheader -i 0; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; }
probe before > "$OUT/probe-$L.txt"
cd "$ROOT" || exit 1
"$PY" serve/server.py --engine strata --config "$OUT/cfg-$L.json" --port "$PORT" > "$OUT/server-$L.out" 2>&1 &
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 200 ]; then echo "not ready"; kill $SPID; pkill -f "[v]ram-audit/bin"; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "server exited early"; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s" >> "$OUT/probe-$L.txt"
probe "after load" >> "$OUT/probe-$L.txt"
"$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy-$L-r1.txt" 2> "$OUT/greedy-$L-r1.err"
[ -z "$SCREEN" ] && "$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy-$L-r2.txt" 2> "$OUT/greedy-$L-r2.err"
if [ -n "$SCREEN" ]; then
  "$PY" "$W/bench/bench_screen.py" "http://127.0.0.1:$PORT" "$L" > "$OUT/bench-$L.json" 2> "$OUT/bench-$L.err"
else
  "$PY" "$W/bench/bench_server.py" "http://127.0.0.1:$PORT" "$L" > "$OUT/bench-$L.json" 2> "$OUT/bench-$L.err"
fi
RC=$?
probe "after bench" >> "$OUT/probe-$L.txt"
kill $SPID 2>/dev/null; sleep 3
pkill -f "[v]ram-audit/bin" 2>/dev/null; sleep 3; pkill -9 -f "[v]ram-audit/bin" 2>/dev/null
if [ $RC -eq 0 ] && [ -s "$OUT/bench-$L.json" ]; then touch "$OUT/$L.ok"; fi
echo "bench rc=$RC"
