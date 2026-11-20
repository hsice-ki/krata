#!/bin/sh
# usage: one.sh <label> <binary> [ENV=VAL ...]: waits for the GPU 0 lock (retries), then one serve+bench under it
L=$1; B=$2; shift 2
W=$HOME/krata-work/cpu-expert-path
for n in $(seq 1 80); do
  timeout 560 flock -w 120 /tmp/krata-gpu0.lock timeout 540 $W/run/serve_cpu.sh $B $L 8110 "$@" > $W/out-$L.log 2>&1
  if grep -q "^stopped" $W/out-$L.log 2>/dev/null; then echo "attempt $n ok" >> $W/out-$L.log; break; fi
  echo "attempt $n failed" >> $W/attempts-$L.log
done
echo DONE >> $W/out-$L.log
