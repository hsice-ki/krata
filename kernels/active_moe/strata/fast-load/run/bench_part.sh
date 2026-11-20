#!/bin/sh
# managed.py bench command: greedy run of the benchmark prompt, then one decode request. Env: OUT, PORT.
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
HW=$HOME/krata-work/fast-load
U=http://127.0.0.1:$PORT
s=$(date +%s.%N); $PY $HOME/krata-work/vram-audit/bench/greedy.py $U > $OUT/greedy.txt 2> $OUT/greedy.err; echo "$s $(date +%s.%N) greedy" >> $OUT/phases.txt
s=$(date +%s.%N); $PY $HW/decode_one.py $U > $OUT/decode.txt 2> $OUT/decode.err; echo "$s $(date +%s.%N) decode" >> $OUT/phases.txt
