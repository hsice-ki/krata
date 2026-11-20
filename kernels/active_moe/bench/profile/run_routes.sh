#!/bin/sh
# Real decode routes for the routing-skew analysis: greedy, CPU only (no GPU, no lock needed), llama.cpp 9d25e0014.
# For each prompt in prompts/pN.txt, 256 generated tokens; the top-8 expert ids of every layer and token go to
# routes/routes_<tag>.txt (format: see route_capture.cpp). Run from the folder that holds the built
# llama.cpp checkout (LLAMA=path, default ./llama.cpp, built with llama-eval-callback in build-cpu).
# Usage: sh run_routes.sh <model.gguf> <out_dir>
set -e
MODEL=$1
OUT=$2
LLAMA=${LLAMA:-./llama.cpp}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for p in p1 p2 p3 p4 p5 p6; do
  rm -f "$OUT/routes_$p.txt"
  ROUTE_FILE="$OUT/routes_$p.txt" PROMPT_TAG=$p \
    LD_LIBRARY_PATH="$LLAMA/build-cpu/bin" \
    "$LLAMA/build-cpu/bin/llama-eval-callback" -m "$MODEL" -f "$HERE/prompts/$p.txt" -n 256 \
    -ngl 0 -c 2048 -t 48 2> "$OUT/capture_$p.log"
  tail -1 "$OUT/capture_$p.log"
done
