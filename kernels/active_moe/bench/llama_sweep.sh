#!/bin/sh
# Find the fastest --n-cpu-moe that fits the GPU, then benchmark it.
# Env: M (model .gguf, required), LLAMA (llama binary), PORT (server port), NS (space-separated n-cpu-moe values).
set -eu
M=${M:?set M to the .gguf model path}
LLAMA=${LLAMA:-$HOME/.local/bin/llama}
PORT=${PORT:-8091}
NS=${NS:-40 34 30 27 24 22}

cd "$(dirname "$0")"

# Hold the GPU 0 lock for the whole run: the lock is released when this shell exits, even on Ctrl-C.
exec 9>/tmp/krata-gpu0.lock
flock 9

P=
stop_server() {
  if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then
    kill "$P" 2>/dev/null || true
    wait "$P" 2>/dev/null || true
  fi
  P=
  # Wait until nothing listens on PORT. curl exit 7 means connection refused.
  i=0
  while port_open; do
    i=$((i + 1))
    [ "$i" -le 60 ] || { echo "port $PORT still in use after stop" >&2; return 1; }
    sleep 1
  done
}
port_open() {
  curl -s -m 1 -o /dev/null "http://127.0.0.1:$PORT/"
  [ $? -ne 7 ]
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if port_open; then
  echo "port $PORT is already in use; set PORT to a free port" >&2
  exit 1
fi

for N in $NS; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 "$LLAMA" serve -m "$M" \
    -ngl 99 --n-cpu-moe "$N" -c 4096 -fa on --parallel 1 --port "$PORT" --host 127.0.0.1 \
    > "llama_$N.log" 2>&1 9>&- &
  P=$!
  ok=0
  i=0
  while [ "$i" -lt 90 ]; do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$P" 2>/dev/null || break
    sleep 2
    i=$((i + 1))
  done
  if [ "$ok" = 1 ]; then
    r=$(python3 bench_server.py "http://127.0.0.1:$PORT" "llama.cpp n-cpu-moe=$N")
    echo "$r vram=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader)"
  else
    echo "n-cpu-moe=$N did not start: $(grep -iE "out of memory|error" "llama_$N.log" | head -1)"
  fi
  stop_server
  P=
done
