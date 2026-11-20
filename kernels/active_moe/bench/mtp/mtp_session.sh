#!/bin/sh
# One server session on the 3050, run under: timeout S flock -w 120 /tmp/krata-gpu0.lock timeout S ./mtp_serve.sh ...
# usage: FULL_ARGS="--decode bench,code --prefill --long" mtp_session.sh <binary> <label> <off|on> <port>
# Front end and config as in strata/BUILD.md (serve/server.py --engine strata). Only the drafter changes:
# "on" sets "drafting": "mtp" and "mtp": true and adds --mtp $MTP_N (default 4); "off" sets both off.
set -u
BIN=$1; LABEL=$2; MODE=$3; PORT=$4
W=$HOME/krata-work/mtp-measure
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
ROOT=$W/Strata/terminal
OUT=$W/out/$LABEL; mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
snap() { echo "== $1 $(date -u +%H:%M:%S) uptime: $(uptime | sed 's/.*load/load/')"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,memory.used,temperature.gpu,power.draw --format=csv,noheader -i 0; }
"$PY" - "$BIN" "$PORT" "$OUT/engine.log" "$OUT/cfg.json" "$MODE" <<'PYCFG' || exit 1
import json, os, sys
bin_, port, log, cfg, mode = sys.argv[1:6]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = bin_; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"]
if mode == "on":
    c["drafting"] = "mtp"; c["mtp"] = True
    # this family's MTP is the GGUF's own block: --mtp N drafts N tokens per step (0..7). The folder form
    # (--mtp DIR, --spec) is ignored by this engine (engine log: "ignoring --mtp ... GGUF's own block").
    c["args"] = c["args"] + ["--mtp", os.environ.get("MTP_N", "4")]
else:
    c["drafting"] = "off"; c["mtp"] = False
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
cd "$ROOT" || exit 1
snap "before start"
"$PY" serve/server.py --engine strata --config "$OUT/cfg.json" --port "$PORT" > "$OUT/server.out" 2>&1 &
SPID=$!
i=0
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  i=$((i+1))
  if [ $i -gt 240 ]; then echo "NOT READY in 20 min"; tail -20 "$OUT/server.out"; kill $SPID; exit 1; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "SERVER EXITED EARLY"; tail -30 "$OUT/server.out"; exit 1; fi
  sleep 5
done
echo "ready after $((i*5)) s"
snap "after ready (loaded)"
"$PY" "$W/bench/mtp/mtp_full.py" "http://127.0.0.1:$PORT" "$LABEL" "$OUT/full" $FULL_ARGS > "$OUT/full.out" 2> "$OUT/full.err"
echo "bench rc=$?"
snap "after bench"
grep -h "drafts accepted" "$OUT/engine.log" > "$OUT/drafts.txt"
kill $SPID 2>/dev/null; sleep 5
pkill -f "serve/server.py --engine strata --config $OUT/cfg.json" 2>/dev/null; sleep 3
echo "stopped"
