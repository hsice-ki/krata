#!/bin/sh
# usage: retry.sh <label> [ENV=VAL ...] -- <job args...>: keeps trying for the GPU 0 lock (lock-held runs are retried, not dropped)
L=$1; shift
ENVS=""; while [ "$1" != "--" ]; do ENVS="$ENVS $1"; shift; done; shift
W=$HOME/krata-work/vram-audit
for n in $(seq 1 30); do
  timeout 900 flock -w 120 /tmp/krata-gpu0.lock timeout 840 env $ENVS $W/run/job.sh "$@" > $W/out/run-$L.log 2>&1
  RC=$?
  if [ $RC -eq 0 ] && [ -f $W/out/$L.ok ]; then echo "$L ok attempt $n" >> $W/out/queue2.done; exit 0; fi
  if [ -f $W/out/$L.ok ]; then echo "$L ok attempt $n" >> $W/out/queue2.done; exit 0; fi
  echo "$L attempt $n rc=$RC" >> $W/out/queue2.log
  if grep -q "STRATA_Q36\|strata-q36:.*fit\|cudaMalloc\|out of GPU" $W/out/engine-$L.log 2>/dev/null; then echo "$L failed (engine)" >> $W/out/queue2.done; exit 1; fi
done
echo "$L gave up" >> $W/out/queue2.done
