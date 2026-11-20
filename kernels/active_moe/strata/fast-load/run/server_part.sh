#!/bin/sh
# managed.py --server: engine start under node 0 with vmstat and a per-thread CPU sampler, then the front end (exec).
# Inputs from the environment: OUT (run folder), BIN (engine executable), PORT.
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
HW=$HOME/krata-work/fast-load
: > $OUT/engine.log
( vmstat -t 1 > $OUT/vmstat.txt ) &
( $PY $HW/cpu_sampler.py $OUT/cpu.txt 600 ) &
cd $HOME/krata-work/vram-audit/Strata/terminal || exit 1
exec numactl --cpunodebind=0 --membind=0 $PY serve/server.py --engine strata --config $OUT/cfg.json --port $PORT
