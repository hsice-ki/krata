#!/bin/sh
# The benchmark for the managed run: probes, greedy x2, then the full timed protocol.
W=$HOME/krata-work/coord-timing; O=$W/out; V=$HOME/krata-work/vram-audit
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
U=http://127.0.0.1:8130
probe() { echo "== $1 $(date +%T)"; nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used --format=csv,noheader -i 0; uptime; numactl -H | grep free; grep -E "^(MemFree|Cached|SwapTotal)" /proc/meminfo; }
probe loaded > $O/probe-loaded.txt
for r in $(seq 1 ${GREEDY:-2}); do s=$(date +%s.%N); $PY $V/bench/greedy.py $U > $O/greedy-$r.txt 2>&1; echo "$s $(date +%s.%N) greedy_$r" >> $O/phases.txt; done
s=$(date +%s.%N); $PY $W/timed_bench.py $U $O/requests.txt > $O/result.json 2> $O/bench.err; echo "$s $(date +%s.%N) timed_bench" >> $O/phases.txt
probe after > $O/probe-after.txt
