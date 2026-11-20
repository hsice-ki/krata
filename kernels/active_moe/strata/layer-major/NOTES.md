# Layer-major prompt (issue #84): build and run notes

Patch: [`strata-layer-major.patch`](strata-layer-major.patch). It changes only `engine/src/qwen35/q36_engine.cu`
and applies on top of the cpu-path NUMA patch and the fast-load patch, in that order, to a Strata 0.1.62 tree at
`58ee322`:

    git clone --no-hardlinks <strata> Strata && cd Strata && git checkout 58ee322
    git apply strata/cpu-path/strata-cpu-path.patch
    git apply strata/fast-load/strata-fast-load.patch
    git apply strata/layer-major/strata-layer-major.patch

Switch: `STRATA_Q36_LAYER_MAJOR=1` in the engine's environment. Default off: with the variable unset the code path is
the chunked path, unchanged (the new branches in `stream_take` and `stream_done` test a flag that is false).

What the switch does is in [`../../layer_major.md`](../../layer_major.md).

## Build (GPU host, toolchain from `~/megakernels/prototype/env.sh`)

    . ~/megakernels/prototype/env.sh
    CM=~/krata-work/measure-real-states-3060/buildtools/bin/cmake
    $CM -S engine -B build-lm -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
        -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
        -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
        -DCMAKE_CUDA_HOST_COMPILER=g++ -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
    $CM --build build-lm --target strata -j12

The binary is `build-lm/strata`. The build log has only warnings (unused functions in the unmodified kernels).

## Run and measure

The scripts are in [`run/`](run/): `server.sh` (engine start on node 0 under the Strata front end, `exec`), `cfg.py`
(launch record plus `--kv q4_0 --mtp 1 --pool-workers 11`, the same config as the fast-load rows), `greedy_prefill.py`
(greedy completion of a fixed long prompt, prints the md5), and `bench_server.py` (copied from `bench/`, needed by the
other two).

    # A: chunked (env unset); B: layer-major
    python bench/paired.py --baseline "sh run/server.sh BIN OUT_A 8150" \
        --variant "env STRATA_Q36_LAYER_MAJOR=1 sh run/server.sh BIN OUT_B 8150" \
        --ready-url http://127.0.0.1:8150/v1/models --label-a chunked --label-b layer-major \
        --prefill-only --prefill-tokens 2397 --lock-wait 900 --outdir out/pair-2397

The engine log shows which path ran: `strata-q36: layer-major prompt: N tokens in K chunks of 512` is printed once
per prompt on the layer-major path.

## Gotchas

- `greedy_prefill.py` needs `bench_server.py` next to it (it imports it from its own folder).
- The paired runner takes the GPU lock itself (`--lock-wait`). A run that waits longer than the lock wait exits 5 and
  has produced no numbers: rerun it.
- The layer-major path is used only by the serve path with one session and no other slot decoding and no pictures
  (see `layer_major.md`, "What is not done").
