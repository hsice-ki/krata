#!/bin/sh
# serve.sh OUTDIR LABEL ENGINE PORT [engine args...]
# The front end (exec, so managed.py owns it) with ENGINE on NUMA node 0 (owner rule, 2026-11-20). Writes
# OUTDIR/cfg-LABEL.json from the installed launch record (read only): the engine's arguments plus --kv q4_0 and
# --pool-workers 11, and the MTP flags when --mtp is among them. Engine stderr goes to OUTDIR/engine-LABEL.log (appended).
# SERVE_DRY=1 writes the config and exits (no engine, no GPU). Environment variables (STRATA_*) are inherited.
OUT=$1; LABEL=$2; EXE=$3; PORT=$4; shift 4
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
FRONT=${COMBINED:-$HOME/krata-work/combined}/Strata/terminal
mkdir -p "$OUT"
"$PY" - "$OUT" "$LABEL" "$EXE" "$PORT" "$*" <<'PYCFG' || exit 1
import json, os, shlex, sys
out, label, exe, port, extra = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), shlex.split(sys.argv[5])
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c["exe"] = exe; c["port"] = port; c["log"] = os.path.join(out, f"engine-{label}.log")
c["args"] = c["args"] + ["--kv", "q4_0", "--pool-workers", "11"] + extra
mtp = "--mtp" in extra
c["drafting"] = "mtp" if mtp else "off"; c["mtp"] = mtp
json.dump(c, open(os.path.join(out, f"cfg-{label}.json"), "w"), indent=1)
print("cfg", label, " ".join(c["args"]))
PYCFG
[ "${SERVE_DRY:-0}" = 1 ] && exit 0
cd "$FRONT" || exit 1
exec numactl --cpunodebind=0 --membind=0 env STRATA_NUMA_POOL=0 "$PY" serve/server.py --engine strata \
  --config "$OUT/cfg-$LABEL.json" --port "$PORT"
