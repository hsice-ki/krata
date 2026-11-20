#!/bin/sh
# Find the fastest --n-cpu-moe that fits the RTX 3050, then benchmark it.
M=/home/runner/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
cd /home/runner/megakernels/bench
for N in ${NS:-40 34 30 27 24 22}; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /home/runner/.local/bin/llama serve -m "$M" \
    -ngl 99 --n-cpu-moe "$N" -c 4096 -fa on --parallel 1 --port 8091 --host 127.0.0.1 \
    > llama_$N.log 2>&1 &
  P=$!
  ok=0
  for i in $(seq 1 90); do
    curl -sf 127.0.0.1:8091/health >/dev/null && { ok=1; break; }
    kill -0 $P 2>/dev/null || break
    sleep 2
  done
  if [ $ok = 1 ]; then
    r=$(python3 bench_server.py http://127.0.0.1:8091 "llama.cpp n-cpu-moe=$N")
    echo "$r vram=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader)"
  else
    echo "n-cpu-moe=$N did not start: $(grep -iE "out of memory|error" llama_$N.log | head -1)"
  fi
  kill $P 2>/dev/null; wait $P 2>/dev/null; sleep 3
done
