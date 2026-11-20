#!/bin/sh
# Decode traces for the expert-prediction study: greedy, thinking off, CPU only, one llama.cpp process per prompt.
# Socket rule: node 0 only (numactl --cpunodebind=0 --membind=0), 12 threads. Each prompt holds the GPU 0 lock
# for one run, so other workers can interleave between prompts.
# Run on the GPU host from the folder that holds llama.cpp/build-cpu (built from capture_hidden.cpp):
#   sh run_capture.sh <model.gguf> <out_dir> <n_predict> <prompt tags...>
# Logs drift (nvidia-smi clocks, uptime) before and after every prompt into <out_dir>/drift.log.
set -u
MODEL=$1
OUT=$2
NPRED=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
LLAMA=${LLAMA:-$HERE/llama.cpp}
BIN=$LLAMA/build-cpu/bin/llama-eval-callback
mkdir -p "$OUT"
for tag in "$@"; do
  {
    echo "== $tag start $(date -u +%FT%TZ)"
    uptime
    nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
  } >> "$OUT/drift.log" 2>&1
  rm -f "$OUT/$tag.bin" "$OUT/$tag.bin.tokens" "$OUT/$tag.bin.txt"
  TRACE_FILE="$OUT/$tag.bin" PROMPT_TAG=$tag LD_LIBRARY_PATH="$LLAMA/build-cpu/bin" \
    timeout 1000 flock -w 900 /tmp/krata-gpu0.lock \
    timeout 800 nice -n 19 numactl --cpunodebind=0 --membind=0 \
    "$BIN" -m "$MODEL" -f "$HERE/prompts/$tag.txt" -n "$NPRED" -ngl 0 -c 2048 -t 12 \
    > "$OUT/$tag.out" 2> "$OUT/$tag.err"
  rc=$?
  {
    echo "== $tag rc=$rc end $(date -u +%FT%TZ)"
    uptime
    nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
  } >> "$OUT/drift.log" 2>&1
  tail -1 "$OUT/$tag.err"
done
