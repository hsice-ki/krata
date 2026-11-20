#!/bin/sh
# managed.py --server: one engine start on node 0 under the Strata front end (exec). usage: server.sh BIN OUTDIR PORT
# Switches for the engine (for example STRATA_Q36_LAYER_MAJOR=1) come from the caller's environment and reach the engine.
BIN=$1; OUT=$2; PORT=$3
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
HW=$HOME/krata-work/layer-major-prefill/run
W=$HOME/krata-work/layer-major-prefill
mkdir -p "$OUT"
$PY $HW/${CFGPY:-cfg.py} "$BIN" "$PORT" "$OUT/engine.log" "$OUT/cfg.json" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 STRATA_NUMA_POOL=0
cd $W/Strata/terminal || exit 1
exec numactl --cpunodebind=0 --membind=0 $PY serve/server.py --engine strata --config "$OUT/cfg.json" --port "$PORT"
