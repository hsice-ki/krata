#!/bin/sh
# usage: strata_job.sh <label> <port> <exe> "<extra args>"   (env vars are inherited: put them before the call)
L=$1; PORT=$2; KEY=$3; EXTRA=$4
B=$HOME/krata-work/cpu-expert-path/bin
case $KEY in unmod) EXE=$B/strata-unmod;; il) EXE=$B/il-unmod.sh;; cnil) EXE=$B/cnil-unmod.sh;; numa2) EXE=$B/strata-numa2;; numa2t) EXE=$B/strata-numa2t;; sync) EXE=$B/strata-sync;; *) echo bad key; exit 1;; esac
W=$HOME/krata-work/cpu-expert-path
OUT=$W/out2
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
mkdir -p $OUT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
"$PY" - "$EXE" "$PORT" "$OUT/engine-$L.log" "$OUT/cfg-$L.json" "$EXTRA" <<'PYCFG' || exit 1
import json, os, sys, shlex
exe, port, log, cfg, extra = sys.argv[1:6]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = exe; c["port"] = int(port); c["log"] = log
c["args"] = c["args"] + ["--kv", "q4_0"] + shlex.split(extra)
d = os.environ.get("DRAFTING", "off")
c["drafting"] = d
c["mtp"] = d == "mtp"
json.dump(c, open(cfg, "w"), indent=1)
print("cfg args:", " ".join(c["args"]))
PYCFG
exec "$W/run/serve_any.sh" "$L" "$PORT" "[c]pu-expert-path/bin" "$PY" "$HOME/krata-work/cpu-expert-path/Strata/terminal/serve/server.py" --engine strata --config "$OUT/cfg-$L.json" --port "$PORT"
