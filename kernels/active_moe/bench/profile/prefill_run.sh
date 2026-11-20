#!/bin/sh
# Whole-model prefill of one engine on the RTX 3050: a sweep over prompt lengths, or one nsys-traced request.
#   sh prefill_run.sh strata <bin> <label> <port> <max_context> sweep <out_dir>
#   sh prefill_run.sh strata <bin> <label> <port> <max_context> nsys  <out_dir> <length>
#   sh prefill_run.sh llama  <llama_bin> <label> <port> <max_context> sweep|nsys <out_dir> [length]
# Run under the GPU 0 lock:  timeout S flock -w 120 /tmp/krata-gpu0.lock timeout S sh prefill_run.sh ...
# One CPU socket only (owner rule, 2026-11-20): every process runs under numactl --cpunodebind=0 --membind=0,
# with 12 CPU threads (Strata: --cpu-threads 12 and STRATA_NUMA_POOL=0, one pool slice; llama.cpp: -t 12 -tb 12).
# Strata: the launch record of preset q36-3050 is copied (model, flags, --kv q4_0) with the executable, port and
# context changed; the source tree's front end (terminal/serve/server.py) starts it. Nothing installed is touched.
# llama.cpp: the flags of the decode profile (-ngl 99 --n-cpu-moe 30 -fa on), only the context and threads changed.
set -e
ENGINE=$1; BIN=$2; LABEL=$3; PORT=$4; CTX=$5; MODE=$6; OUT=$7; LEN=$8
W=$HOME/krata-work/prefill-profile
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
NSYS=$HOME/cuda-12.8/target-linux-x64/nsys
NUMA="numactl --cpunodebind=0 --membind=0"
MODEL=$HOME/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export STRATA_NUMA_POOL=0
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
SESSION=pf-$LABEL-$PORT
EXE=$BIN
echo "before: $(uptime)"
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1

if [ "$MODE" = nsys ]; then
  # the engine runs under `nsys launch`; `nsys start` and `nsys stop` bracket one request
  printf '#!/bin/sh\nexec %s "%s" launch --session-new=%s --trace=cuda,osrt --cuda-graph-trace=node "%s" "$@"\n' \
    "$NUMA" "$NSYS" "$SESSION" "$BIN" > "$OUT/nsys-wrap.sh"
  chmod +x "$OUT/nsys-wrap.sh"
  EXE=$OUT/nsys-wrap.sh
fi

if [ "$ENGINE" = strata ]; then
  "$PY" - "$EXE" "$PORT" "$CTX" "$OUT/engine-$MODE-$LABEL.log" "$OUT/cfg-$MODE-$LABEL.json" <<'PYCFG'
import json, os, sys
exe, port, ctx, log, cfg = sys.argv[1:6]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = exe; c["port"] = int(port); c["log"] = log
a = c["args"]
i = a.index("--max-context"); a[i + 1] = ctx
if os.environ.get("PREFILL_CHUNK"):   # screening: a prompt chunk other than auto (the engine's --prefill N)
    a[a.index("--prefill") + 1] = os.environ["PREFILL_CHUNK"]
c["args"] = a + ["--kv", "q4_0", "--cpu-threads", "12"]
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
  cd "$W/Strata/terminal"
  $NUMA "$PY" serve/server.py --engine strata --config "$OUT/cfg-$MODE-$LABEL.json" --port "$PORT" > "$OUT/server-$MODE-$LABEL.out" 2>&1 &
else
  $NUMA "$EXE" serve -m "$MODEL" -ngl 99 --n-cpu-moe 30 -c "$CTX" -fa on --parallel 1 -t 12 -tb 12 --port "$PORT" > "$OUT/server-$MODE-$LABEL.out" 2>&1 &
fi
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 300 ]; then echo "not ready in 10 min"; kill $SPID 2>/dev/null; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "server exited early"; tail -5 "$OUT/server-$MODE-$LABEL.out"; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s"
URL=http://127.0.0.1:$PORT

if [ "$MODE" = sweep ]; then
  $NUMA "$PY" "$HERE/prefill_lengths.py" "$URL" "$LABEL" "$OUT/prefill-$LABEL.json" \
    --lengths ${LENGTHS:-256,1024,2397,8000} --runs ${RUNS:-7} --runs-for 8000:3 > "$OUT/prefill-$LABEL.out" 2> "$OUT/prefill-$LABEL.err" || echo "sweep rc=$?"
  cat "$OUT/prefill-$LABEL.out" 2>/dev/null || true
else
  # for each length in LEN (comma list): a warm-up outside the trace, then one traced request, one report each
  for L in $(echo "$LEN" | tr , ' '); do
    $NUMA "$PY" "$HERE/prefill_lengths.py" "$URL" "$LABEL" "$OUT/warm-$LABEL-$L.json" --lengths "$L" --runs 1 > /dev/null 2> "$OUT/warm-$LABEL-$L.err" || echo "warm-up rc=$?"
    # the traced request reuses the warm-up's prompt plan, so the window holds only that request (no calibration)
    PLAN=$(sed -n 's/^target [0-9]*: \([0-9]*\) paragraphs (+\([0-9]*\) words).*/\1,\2/p' "$OUT/warm-$LABEL-$L.err" | head -1)
    echo "plan for $L: $PLAN"
    "$NSYS" start --session=$SESSION -o "$OUT/${LABEL}_prefill_$L.nsys-rep" --force-overwrite=true --cpuctxsw=none
    $NUMA "$PY" "$HERE/prefill_lengths.py" "$URL" "$LABEL" "$OUT/traced-$LABEL-$L.json" --lengths "$L" --runs 1 --no-warmup --fixed-plan "$PLAN" > "$OUT/traced-$LABEL-$L.out" 2> "$OUT/traced-$LABEL-$L.err" || echo "traced rc=$?"
    "$NSYS" stop --session=$SESSION
    tail -1 "$OUT/traced-$LABEL-$L.err" || true
  done
fi

kill $SPID 2>/dev/null || true
sleep 3
# only this run's engine: the Strata engine is "<bin> --serve ...", llama is the full command line of this run
if [ "$ENGINE" = strata ]; then PAT="$BIN --serve"; else PAT="$BIN serve -m $MODEL -ngl 99 --n-cpu-moe 30 -c $CTX -fa on --parallel 1 -t 12 -tb 12 --port $PORT"; fi
pkill -u "$(id -u)" -f "$PAT" 2>/dev/null || true
sleep 3
pkill -9 -u "$(id -u)" -f "$PAT" 2>/dev/null || true
echo "after: $(uptime)"
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
echo "stopped"
