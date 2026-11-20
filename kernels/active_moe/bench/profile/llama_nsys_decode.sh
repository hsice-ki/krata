#!/bin/sh
# One nsys-traced decode of llama serve (--n-cpu-moe 30) on the 3050: nsys profile wraps the server for a fixed
# window (--duration), the client sends one 128-token greedy request as soon as the server answers.
# The window also holds the model load (about 5 s from the page cache); the analysis uses the decode tokens only.
# Run under the GPU lock with a time limit:
#   timeout 600 flock -w 120 /tmp/krata-gpu0.lock timeout 500 sh llama_nsys_decode.sh <out_dir>
set -u
OUT=${1:-llama_prof_nsys}
MODEL=$HOME/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
NSYS=$HOME/cuda-12.8/target-linux-x64/nsys
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=8091
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then echo "port $PORT in use; abort"; exit 1; fi
"$NSYS" profile --trace=cuda,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none --duration=120 --force-overwrite=true \
  -o "$OUT/llama_decode" "$HOME/.local/bin/llama" serve -m "$MODEL" -ngl 99 --n-cpu-moe 30 -c 4096 -fa on \
  --parallel 1 --port $PORT > "$OUT/server-nsys.log" 2>&1 &
NPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1)); if [ $i -gt 120 ]; then echo "server not ready"; break; fi; sleep 1
done
echo "ready after ${i}s"
python3 "$HERE/decode_once.py" "http://127.0.0.1:$PORT" 128 > "$OUT/decode_traced.json" 2> "$OUT/decode_traced.err"
echo "decode rc=$?"
wait $NPID; echo "nsys rc=$?"
pkill -u "$(id -u)" -f "llama serve -m $MODEL" 2>/dev/null
sleep 3
pkill -9 -u "$(id -u)" -f "llama serve -m $MODEL" 2>/dev/null
echo done
