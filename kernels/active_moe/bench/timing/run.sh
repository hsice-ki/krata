#!/bin/sh
# One full benchmark of our engine (krata-patched Strata, node 0, --mtp 1, 11 pool workers) under managed.py.
W=$HOME/krata-work/coord-timing; O=$W/out; V=$HOME/krata-work/vram-audit
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
rm -rf $O; mkdir -p $O
{ echo "== before $(date +%T)"; nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used --format=csv,noheader -i 0
  uptime; numactl -H | grep free; grep -E "^(MemFree|Cached|SwapTotal)" /proc/meminfo; swapon --show | wc -l; } > $O/probe-before.txt
$PY - $V/bin/strata-n0 8130 $O/engine.log $O/cfg.json <<'PYCFG'
import json, os, sys
exe, port, log, cfg = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c.update(exe=exe, port=int(port), log=log, drafting="mtp", mtp=True)
c["args"] = c["args"] + ["--kv", "q4_0", "--mtp", "1", "--pool-workers", "11"]
json.dump(c, open(cfg, "w"), indent=1)
PYCFG
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
python3 $W/bench/managed.py --gpu 0 --timeout 2400 --grace 60 --lock-wait 900 --timeline $O/timeline.txt \
  --server "sh $W/server_part.sh" --server-log $O/server.out --ready-url http://127.0.0.1:8130/v1/models --ready-timeout 900 \
  -- sh $W/bench_part.sh
echo "managed exit $?" > $O/exit.txt
{ echo "== leftovers after (should be empty):"; pgrep -af "vram-audit/bin|serve/server.py|vmstat|tail -F" | grep -v pgrep; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > $O/leftovers.txt 2>&1
