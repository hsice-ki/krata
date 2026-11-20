#!/bin/sh
# usage: serve_any.sh <label> <port> <stop-pattern> <cmd...>
# Starts <cmd> (a server listening on <port>), waits for /v1/models, runs greedy twice and the 7-run bench, stops it.
# Writes $OUT/bench-<label>.json, greedy-<label>-r1/r2.txt, server-<label>.out. Creates $OUT/<label>.ok on success.
L=$1; PORT=$2; PAT=$3; shift 3
W=$HOME/krata-work/cpu-expert-path
OUT=$W/out2
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
mkdir -p "$OUT"; rm -f "$OUT/$L.ok"
echo "uptime before: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
"$@" > "$OUT/server-$L.out" 2>&1 &
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 200 ]; then echo "not ready"; kill $SPID; pkill -f "$PAT"; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "server exited early"; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s"
"$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy-$L-r1.txt" 2> "$OUT/greedy-$L-r1.err"
"$PY" "$W/bench/greedy.py" "http://127.0.0.1:$PORT" > "$OUT/greedy-$L-r2.txt" 2> "$OUT/greedy-$L-r2.err"
"$PY" "$W/bench/bench_server.py" "http://127.0.0.1:$PORT" "$L" > "$OUT/bench-$L.json" 2> "$OUT/bench-$L.err"
RC=$?
echo "uptime after: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
kill $SPID 2>/dev/null; sleep 3
pkill -f "$PAT" 2>/dev/null; sleep 3; pkill -9 -f "$PAT" 2>/dev/null
if [ $RC -eq 0 ] && [ -s "$OUT/bench-$L.json" ]; then touch "$OUT/$L.ok"; fi
echo "bench rc=$RC"
