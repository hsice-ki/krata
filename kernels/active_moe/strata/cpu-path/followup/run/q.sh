#!/bin/sh
# usage: q.sh <label> <cmd...>: retries the GPU lock until <label>.ok exists (or 80 tries). Foreground-safe via setsid nohup.
L=$1; shift
W=$HOME/krata-work/cpu-expert-path
for n in $(seq 1 80); do
  [ -f $W/out2/$L.ok ] && break
  timeout 1500 flock -w 120 /tmp/krata-gpu0.lock timeout 1400 "$@" > $W/out2/q-$L.log 2>&1
  [ -f $W/out2/$L.ok ] && { echo "ok attempt $n" >> $W/out2/q-$L.log; break; }
  echo "attempt $n failed" >> $W/out2/attempts-$L.log
done
echo DONE >> $W/out2/q-$L.log
