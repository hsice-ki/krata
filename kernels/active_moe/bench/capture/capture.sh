#!/bin/sh
# Captures the real MoE-block inputs of a Qwen3.6 GGUF for prompt.txt, with llama.cpp 9d25e0014 (build 12375), CPU only.
# Writes attn_post_norm-<L>.bin and ffn_moe_topk-<L>.bin for every layer L into OUT (see dump_moe_inputs.cpp).
# Usage: sh capture.sh /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf /path/to/out_dir
# Needs git, cmake, ninja and a C++17 compiler. GGML_OPENMP=OFF avoids a link error with some conda linkers.
set -e
MODEL=$1
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${LLAMA_SRC:-llama.cpp-src}
if [ ! -d "$SRC" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" checkout -q 9d25e0014
cp "$HERE/dump_moe_inputs.cpp" "$SRC/examples/eval-callback/eval-callback.cpp"
cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=ON
cmake --build "$SRC/build" --target llama-eval-callback -j
mkdir -p "$OUT"
DUMP_DIR="$OUT" LD_LIBRARY_PATH="$SRC/build/bin" "$SRC/build/bin/llama-eval-callback" \
  -m "$MODEL" -f "$HERE/prompt.txt" -ngl 0 -c 1024 -b 1024 -ub 1024 -t 48 -n 1
