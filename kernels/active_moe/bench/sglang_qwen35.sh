#!/bin/bash
# Single-stream prefill and decode of Qwen3.5-2B-MoE-A1.3B in SGLang on one GPU.
#   bench/sglang_qwen35.sh stock|krata
# stock: the image as shipped. krata: the same server with sglang_models/ (kernel decode).
# Settings: MODEL_DIR (required), GPU (1), RUNS (5), GAP seconds between runs (30), IMAGE, OUT.
set -eu
variant=${1:?usage: sglang_qwen35.sh stock|krata}
case $variant in stock|krata) ;; *) echo "unknown variant: $variant" >&2; exit 1 ;; esac
: "${MODEL_DIR:?set MODEL_DIR to the model directory}"
GPU=${GPU:-1} RUNS=${RUNS:-5} GAP=${GAP:-30}
IMAGE=${IMAGE:-lmsysorg/sglang:latest}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/q35moe/results}
CACHE=${CACHE:-$HOME/q35moe/torch_extensions}
name=q35moe-$variant
mkdir -p "$OUT" "$CACHE"
rm -f "$OUT/$variant".*

extra=()
if [ "$variant" = krata ]; then
  extra=(-e SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models -e PYTHONPATH=/krata)
fi

trap 'docker logs "$name" > "$OUT/$variant.server.log" 2>&1; docker rm -f "$name" > /dev/null' EXIT
docker rm -f "$name" > /dev/null 2>&1 || true
docker run -d --name "$name" --gpus "device=$GPU" --ipc=host \
  -v "$MODEL_DIR:/model:ro" -v "$SRC:/krata:ro" -v "$CACHE:/root/.cache/torch_extensions" -v "$OUT:/results" \
  ${extra[@]+"${extra[@]}"} "$IMAGE" \
  python3 -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 30000 --dtype bfloat16 \
  --context-length 16384 --max-running-requests 8 --cuda-graph-max-bs-decode 8 --mem-fraction-static 0.7 \
  --disable-radix-cache > /dev/null

for i in $(seq 1 180); do
  docker exec "$name" curl -sf localhost:30000/health > /dev/null 2>&1 && break
  [ -n "$(docker ps -q -f name="^$name$")" ] || { echo "server exited, see $OUT/$variant.server.log" >&2; exit 1; }
  [ "$i" -lt 180 ] || { echo "server not ready after 15 minutes" >&2; exit 1; }
  sleep 5
done
# Greedy output for a fixed prompt, to compare the two variants token by token.
docker exec "$name" curl -sf localhost:30000/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":64}}' \
  > "$OUT/$variant.greedy.json"
if [ "$variant" = krata ] && ! docker logs "$name" 2>&1 | grep -q "krata kernel bound"; then
  echo "the krata kernel was never called" >&2; exit 1
fi

first=1
# label, input tokens, output tokens, prompts per run
while read -r label in out prompts; do
  for run in $(seq 1 "$RUNS"); do
    [ $first = 1 ] || sleep "$GAP"
    first=0
    echo "$label run$run" | tee -a "$OUT/$variant.manifest"
    docker exec "$name" python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port 30000 \
      --dataset-name random --random-input-len "$in" --random-output-len "$out" --random-range-ratio 1.0 \
      --num-prompts "$prompts" --max-concurrency 1 --seed "$run" --warmup-requests 2 --tokenizer /model \
      --disable-tqdm --output-file "/results/$variant.jsonl" > "$OUT/$variant.$label.run$run.log" 2>&1 < /dev/null
  done
done <<EOF
prefill_512 512 1 16
prefill_2048 2048 1 16
prefill_8192 8192 1 16
decode 128 512 8
EOF
echo "done: $OUT/$variant.jsonl"
