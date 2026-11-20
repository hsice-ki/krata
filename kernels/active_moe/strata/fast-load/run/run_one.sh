#!/bin/sh
# One engine start under managed.py, then greedy + one decode. usage: run_one.sh BIN LABEL cold|warm OUTDIR
BIN=$1; LABEL=$2; CACHE=$3; O=$4
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
HW=$HOME/krata-work/fast-load
GGUF=$HOME/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
export OUT=$O PORT=8140 BIN
mkdir -p $O; rm -f $O/timeline.txt $O/phases.txt
{ echo "== $LABEL $CACHE before $(date +%T)"; uptime; } > $O/load-before.txt
if [ "$CACHE" = cold ]; then
  $PY -c "import os; fd=os.open('$GGUF', os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)"
else
  cat $GGUF > /dev/null
fi
grep -E "^(Cached|MemFree)" /proc/meminfo > $O/cache-before.txt
$PY $HW/cfg.py $BIN $PORT $O/engine.log $O/cfg.json
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
$PY $HW/managed.py --gpu 0 --timeout 900 --grace 60 --lock-wait 900 --timeline $O/timeline.txt \
  --server "sh $HW/server_part.sh" --server-log $O/server.out --ready-url http://127.0.0.1:$PORT/v1/models --ready-timeout 900 \
  -- sh $HW/bench_part.sh
echo "managed exit $?" > $O/exit.txt
{ echo "== after $(date +%T)"; uptime; } > $O/load-after.txt
