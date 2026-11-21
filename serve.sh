#!/bin/sh
# krata server: the tuned Strata build (combined patches, PR #102) serving an OpenAI-compatible API and a web chat page.
#
#   ./serve.sh start      start (waits until it answers), prints the address
#   ./serve.sh stop       stop the server and the engine, release the GPU lock
#   ./serve.sh status     running? answering? uptime and the last phases
#   ./serve.sh logs       follow the server and engine logs
#   ./serve.sh tunnel     print the ssh command that forwards the port to your PC
#
# What it runs (see kernels/active_moe/combined.md): Qwen3.6-35B-A3B-UD-Q4_K_XL on the RTX 3050 (GPU 0), one CPU socket
# (NUMA node 0), --mtp 1 drafting, the freed decode copies (STRATA_Q36_FREE_PACKED=1) used for expert slots
# (25 expert slots per layer, the most that loads; replaced up to 128 per 32 tokens, round robin over the layers: needs the
# strata/slot-tuning engine patch, see kernels/active_moe/slot_tuning.md), prompt prefill that picks the chunked path up to 512 tokens and layer-major above (STRATA_Q36_LAYER_MAJOR=1), 4096 tokens of context.
# API:  http://127.0.0.1:$PORT/v1/chat/completions (OpenAI), /v1/messages (Anthropic), /v1/models
# Chat: http://127.0.0.1:$PORT/   (the web app the Strata front end serves)
# The server listens on 127.0.0.1 only. Use `./serve.sh tunnel` to reach it from another machine.
#
# Needs: the engine and front end built under $COMBINED (see strata/combined/BUILD.md), a launch record
# from `strata launch --preset q36-3050` (it supplies the model path and the base arguments), numactl, python3.
# The server holds the GPU 0 lock (/tmp/krata-gpu0.lock) while it runs, so benchmarks wait until you stop it.
# Everything it starts runs under kernels/active_moe/bench/managed.py: stopping it leaves no process behind.
#
# Settings (environment): KRATA_PORT (8080), KRATA_EXPERT_VRAM (4.0), KRATA_EXPERT_SLOTS (25; 0 = from KRATA_EXPERT_VRAM, 3.0 gives 21),
# KRATA_REBAL_SWAPS (128; 8 is the stock cap), KRATA_REBAL_RR (1; 0 = stock order), KRATA_MTP (1, 0 turns drafting off),
# KRATA_LAYER_MAJOR (1: prompts up to 512 tokens take the chunked path, longer ones layer-major, so no switch is
# needed; 0 uses the chunked path for every prompt; see kernels/active_moe/chat_latency.md),
# KRATA_PRESERVE_THINKING (1: past replies keep their think block so the next turn reuses the conversation state,
# needs the strata/prefix-reuse/01 front-end patch; 0 re-reads the whole history every turn; see prefix_reuse.md),
# KRATA_SERVE_DIR (~/krata-serve: logs, config, pid), COMBINED, KRATA_ENGINE, KRATA_PY, KRATA_LAUNCH_RECORD.
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
STATE=${KRATA_SERVE_DIR:-$HOME/krata-serve}
PORT=${KRATA_PORT:-8080}
COMBINED=${COMBINED:-$HOME/krata-work/combined}
ENGINE=${KRATA_ENGINE:-$COMBINED/Strata/build/strata}
FRONT=${KRATA_FRONT:-$COMBINED/Strata/terminal}
PY=${KRATA_PY:-$HOME/krata-work/strata-prototype/venv-strata/bin/python}
RECORD=${KRATA_LAUNCH_RECORD:-$HOME/.local/state/strata/launch/q36-3050.json}
EXPERT_VRAM=${KRATA_EXPERT_VRAM:-4.0}
SLOTS=${KRATA_EXPERT_SLOTS:-25}
SWAPS=${KRATA_REBAL_SWAPS:-128}
RR=${KRATA_REBAL_RR:-1}
MTP=${KRATA_MTP:-1}
LAYER_MAJOR=${KRATA_LAYER_MAJOR:-1}
PRESERVE=${KRATA_PRESERVE_THINKING:-1}
MANAGED=$ROOT/kernels/active_moe/bench/managed.py
PIDFILE=$STATE/managed.pid
URL=http://127.0.0.1:$PORT

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }
answers() { curl -sf -m 3 "$URL/v1/models" >/dev/null 2>&1; }

start() {
  if running; then echo "already running (pid $(cat "$PIDFILE")): $URL"; return 0; fi
  for f in "$ENGINE" "$FRONT/serve/server.py" "$RECORD" "$MANAGED"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
  done
  mkdir -p "$STATE"
  # engine configuration: the installed launch record's arguments plus the tuned ones
  "$PY" - "$RECORD" "$ENGINE" "$PORT" "$STATE" "$EXPERT_VRAM" "$MTP" "$SLOTS" <<'PYCFG'
import json, os, sys
rec, exe, port, state, vram, mtp, slots = sys.argv[1:8]
c = json.load(open(rec))
extra = ["--kv", "q4_0", "--pool-workers", "11", "--expert-vram", vram]
if slots != "0":
    extra += ["--expert-slots", slots]
if mtp != "0":
    extra += ["--mtp", mtp]
c.update(exe=exe, port=int(port), host="127.0.0.1", log=os.path.join(state, "engine.log"),
         args=c["args"] + extra, drafting="mtp" if mtp != "0" else "off", mtp=mtp != "0")
json.dump(c, open(os.path.join(state, "cfg.json"), "w"), indent=1)
PYCFG
  cat > "$STATE/run_server.sh" <<EOF
#!/bin/sh
cd "$FRONT" || exit 1
exec numactl --cpunodebind=0 --membind=0 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
  STRATA_NUMA_POOL=0 STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=$LAYER_MAJOR STRATA_PRESERVE_THINKING=$PRESERVE \\
  STRATA_Q36_REBAL_SWAPS=$SWAPS $( [ "$RR" = 1 ] && echo STRATA_Q36_REBAL_RR=1 ) \\
  "$PY" serve/server.py --engine strata --config "$STATE/cfg.json" --port $PORT
EOF
  : > "$STATE/timeline.txt"
  # managed.py owns the server: the "benchmark" is a long sleep, so the run ends only when stopped
  nohup setsid python3 "$MANAGED" --gpu 0 --lock-wait 120 --timeout 604800 --grace 120 \
    --server "sh $STATE/run_server.sh" --server-log "$STATE/server.log" \
    --ready-url "$URL/v1/models" --ready-timeout 900 --timeline "$STATE/timeline.txt" \
    -- sleep 604790 > "$STATE/managed.log" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  printf "starting"
  i=0
  while ! answers; do
    running || { echo; echo "stopped while starting, see $STATE/managed.log and $STATE/engine.log" >&2; exit 1; }
    i=$((i+1)); [ $i -gt 450 ] && { echo; echo "not answering after 15 minutes" >&2; exit 1; }
    printf "."; sleep 2
  done
  echo
  echo "ready: chat $URL/   API $URL/v1   (from another machine: ./serve.sh tunnel)"
}

stop() {
  if ! running; then echo "not running"; rm -f "$PIDFILE"; return 0; fi
  kill -TERM "$(cat "$PIDFILE")"
  i=0
  while running; do i=$((i+1)); [ $i -gt 180 ] && { echo "still stopping after 3 minutes" >&2; exit 1; }; sleep 1; done
  rm -f "$PIDFILE"
  echo "stopped, GPU lock released"
}

status() {
  if running; then echo "running (pid $(cat "$PIDFILE")), settings: expert-vram $EXPERT_VRAM, slots $SLOTS, rebalance $SWAPS, mtp $MTP, port $PORT"; else echo "not running"; fi
  if answers; then echo "answering: $URL"; curl -s -m 3 "$URL/v1/models" | head -c 300; echo; else echo "not answering"; fi
  [ -f "$STATE/timeline.txt" ] && tail -4 "$STATE/timeline.txt" | awk '{printf "  %s %s\n", strftime("%T", $1), $2}'
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader -i 0 2>/dev/null || true
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  logs) tail -n 40 -F "$STATE/server.log" "$STATE/engine.log" ;;
  tunnel) echo "ssh -N -L $PORT:127.0.0.1:$PORT $(whoami)@$(hostname)   (or your ssh alias), then open http://localhost:$PORT/" ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
