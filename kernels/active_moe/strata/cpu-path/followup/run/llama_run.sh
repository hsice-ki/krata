#!/bin/sh
# usage: llama_run.sh <label> "<prefix>" "<extra llama args>"   (a self-contained run; creates out2/<label>.ok)
L=$1; PREFIX=$2; EXTRA=$3
W=$HOME/krata-work/cpu-expert-path
OUT=$W/out2
M=$HOME/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
PORT=8111
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
rm -f $OUT/$L.ok
echo "uptime before: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
$PREFIX $HOME/.local/bin/llama serve -m $M -ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1 --port $PORT $EXTRA > $OUT/server-$L.out 2>&1 &
P=$!
i=0
until curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1; do
  i=$((i+1)); if [ $i -gt 150 ] || ! kill -0 $P 2>/dev/null; then echo "server failed"; kill $P 2>/dev/null; exit 1; fi
  sleep 2
done
echo "ready after $((i*2)) s"
$PY $W/bench/greedy.py http://127.0.0.1:$PORT > $OUT/greedy-$L-r1.txt 2> $OUT/greedy-$L-r1.err
$PY $W/bench/greedy.py http://127.0.0.1:$PORT > $OUT/greedy-$L-r2.txt 2> $OUT/greedy-$L-r2.err
$PY $W/bench/bench_server.py http://127.0.0.1:$PORT $L > $OUT/bench-$L.json 2> $OUT/bench-$L.err
RC=$?
echo "uptime after: $(uptime)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader | head -1
kill $P 2>/dev/null; sleep 3; pkill -9 -f "[-]-port $PORT" 2>/dev/null
echo "bench rc=$RC"
if [ $RC -eq 0 ] && [ -s $OUT/bench-$L.json ]; then touch $OUT/$L.ok; fi
