#!/bin/sh
# One bounded run for the prefix-reuse measurements (issue #106): the front end and engine start, the first PROBE_N
# turns of bench/serve/chat_probe.py run, the server stops, and the GPU 0 lock is held only for that time (managed.py).
#
# usage (on the GPU host, from the krata checkout):
#   sh bench/serve/prefix_run.sh NAME PROBE_N [VAR=VAL ...]
#   e.g. sh bench/serve/prefix_run.sh fix3 3 STRATA_PRESERVE_THINKING=1 KRATA_MTP=0
# vars (defaults): KRATA_MTP (1; 0 = drafting off), KRATA_EXPERT_VRAM (3.0; 0 = no expert slots),
#   KRATA_LAYER_MAJOR (0; 1 = layer-major prompt path), STRATA_PRESERVE_THINKING (0; 1 = the fix, patch 01),
#   KRATA_NO_KV (0; 1 = drop --kv q4_0, the engine ignores it anyway)
# needs: the combined build under $COMBINED (default ~/krata-work/combined, see strata/combined/BUILD.md), the patched
#   front end under $FRONT (default ~/krata-work/prefix-reuse/terminal: the combined terminal/ with patches 01 and 02),
#   the installed launch record ~/.local/state/strata/launch/q36-3050.json, numactl, python3 and the serve venv.
# output: $OUT/NAME/ (engine.log, gen.txt with the token ids sent per request, timeline, server.log)
set -eu
NAME=$1; N=$2; shift 2
for kv in "$@"; do export "$kv"; done
HERE=$(cd "$(dirname "$0")/../.." && pwd)            # kernels/active_moe
COMBINED=${COMBINED:-$HOME/krata-work/combined}
FRONT=${FRONT:-$HOME/krata-work/prefix-reuse/terminal}
OUT=${OUT:-$HOME/krata-work/prefix-reuse/runs}
PY=${KRATA_PY:-$HOME/krata-work/strata-prototype/venv-strata/bin/python}
RECORD=${KRATA_LAUNCH_RECORD:-$HOME/.local/state/strata/launch/q36-3050.json}
MTP=${KRATA_MTP:-1}; VRAM=${KRATA_EXPERT_VRAM:-3.0}; LM=${KRATA_LAYER_MAJOR:-0}
PT=${STRATA_PRESERVE_THINKING:-0}; NOKV=${KRATA_NO_KV:-0}
R=$OUT/$NAME; mkdir -p "$R"; rm -f "$R/gen.txt" "$R/engine.log"

# engine config: the launch record's model arguments plus the tuned ones (same as serve.sh)
"$PY" - "$RECORD" "$COMBINED/Strata/build/strata" "$R" "$VRAM" "$MTP" "$NOKV" <<'PYCFG'
import json, os, sys
rec, exe, r, vram, mtp, nokv = sys.argv[1:7]
c = json.load(open(rec))
base = [a for a in c["args"] if a not in ("--kv", "q4_0", "--pool-workers", "11", "--expert-vram", "3.0", "--mtp", "1")]
extra = ([] if nokv == "1" else ["--kv", "q4_0"]) + ["--pool-workers", "11", "--expert-vram", vram]
if mtp != "0":
    extra += ["--mtp", mtp]
c.update(exe=exe, port=8080, host="127.0.0.1", log=os.path.join(r, "engine.log"), args=base + extra,
         drafting="mtp" if mtp != "0" else "off", mtp=mtp != "0")
json.dump(c, open(os.path.join(r, "cfg.json"), "w"), indent=1)
PYCFG
cat > "$R/run_server.sh" <<EOF
#!/bin/sh
cd "$FRONT" || exit 1
exec numactl --cpunodebind=0 --membind=0 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  STRATA_NUMA_POOL=0 STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=$LM STRATA_PRESERVE_THINKING=$PT \\
  STRATA_DUMP_GEN_IDS=$R/gen.txt "$PY" serve/server.py --engine strata --config "$R/cfg.json" --port 8080
EOF
cat > "$R/chat.sh" <<EOF
#!/bin/sh
cd "$HERE/bench/serve" && PROBE_N=$N exec python3 chat_probe.py 1
EOF
chmod +x "$R/run_server.sh" "$R/chat.sh"
cd "$HERE/.." && timeout 540 python3 "$HERE/bench/managed.py" --gpu 0 --lock-wait 300 --timeout 400 --grace 60 \
  --server "sh $R/run_server.sh" --server-log "$R/server.log" --ready-url http://127.0.0.1:8080/v1/models \
  --ready-timeout 600 --timeline "$R/timeline.txt" -- sh "$R/chat.sh"
echo "== engine lines ($NAME)"
grep "strata serve: session\|layer-major prompt" "$R/engine.log" | tail -n "$N" || true
