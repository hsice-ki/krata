# Strata prototype: build and run (issues #10, #13)

Work copy on `runner-MS-7C91`: `~/krata-work/strata-prototype/Strata`, a copy of `~/megakernels/Strata` at commit
`58ee322` (Strata 0.1.62 source). The shared Strata tree and the installed Strata (0.1.59, under
`~/.local/share/strata`) were not edited or stopped.

The change is in [strata-active-moe.patch](strata-active-moe.patch) (`git apply` in a Strata checkout at `58ee322`).
It adds `engine/src/qwen35/q36_active_moe.cu` and `.hpp`, adds the `.cu` to `strata_qwen35` in
`engine/cmake/strata_gpu_engine.cmake`, and gates the fused decode step in `engine/src/qwen35/q36_engine.cu`.

## Toolchain

    . ~/megakernels/prototype/env.sh        # gcc 14.4 (conda), nvcc 12.8, ninja (venv)
    CM=~/krata-work/measure-real-states-3060/buildtools/bin/cmake   # cmake 4.4.5; no cmake on PATH on the host

Strata's `terminal/requirements-build.txt` pins `cmake==4.4.3`, `ninja==1.13.2`. Either works.

## Unmodified build (step 1)

    cd ~/krata-work/strata-prototype/Strata
    $CM -S engine -B build-unmod -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
        -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
        -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CUDA_HOST_COMPILER=g++ \
        -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
    $CM --build build-unmod --target strata -j24

This is the `cuda-compile` preset of `engine/CMakePresets.json` with the architecture set to 86 and tests off.
Result: 131 of 131 steps, no `FAILED`. The binary was copied to `bin/strata-unmod`.

Configure output: `-- Strata: CUDA enabled, arch 86`, `-- Strata: no ggml in this build (own CPU pool, no MMQ, tests off)`.

## Patched build (step 2)

    # after applying strata-active-moe.patch in the same tree:
    $CM --build build-unmod --target strata -j24     # re-runs cmake, compiles q36_active_moe.cu and q36_engine.cu
    cp build-unmod/strata bin/strata-am

Build log excerpt (`build-am.log`):

    [1/5] Building CUDA object CMakeFiles/strata_qwen35.dir/src/qwen35/q36_active_moe.cu.o
    [2/5] Building CUDA object CMakeFiles/strata_qwen35.dir/src/qwen35/q36_engine.cu.o
    [3/5] Linking CXX static library libstrata_qwen35.a
    [4/5] Linking CXX executable strata

The warnings in `q36_engine.cu` (lines 1779, 2017 and two unused functions) are in the unmodified file.

## Run (step 3)

The installed launcher's record for preset `q36-3050` (`~/.local/state/strata/launch/q36-3050.json`) gives the
engine arguments `--native <gguf> --max-context 4096 --prefill auto`, port 8090, GPU 0, `drafting off`, `mtp off`,
vision off, parallel 1. `serve_one.sh` starts the same config through the source tree's own front end
(`Strata/terminal/serve/server.py`, which runs `strata --serve`), with only the executable and the port changed.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 STRATA_Q36_ACTIVE_MOE=<0|1> \
    flock /tmp/krata-gpu0.lock ./serve_one.sh <binary> <label> <0|1> 8096

`serve_one.sh` then waits for `/v1/models`, runs `greedy.py` (the benchmark's decode prompt, greedy, 256 tokens)
and `bench_server.py URL label`, and stops the engine. The front end needs `regex` (`venv-strata`, from
`terminal/requirements.txt`).

The preset's choices file says `kv: q4_0`, but the launch record's engine arguments have no `--kv`. The q36 engine
prints `strata-q36: ignoring --kv q4_0 (not an option of this engine)`, so the runs passed `--kv q4_0` and the engine
used its own KV format for this family. The runs did not test a different KV format.

Scripts (copies in `run/`): `serve_one.sh` (one serve, greedy and bench run, under the flock), `greedy.py`, and
`run_all.sh` (the three runs in order: flag on, flag off, unmodified). `bench_server.py` is
`kernels/active_moe/bench/bench_server.py`, copied to the host unchanged. The source front end needs a venv:
`python3 -m venv venv-strata && venv-strata/bin/pip install -r Strata/terminal/requirements.txt`.

## Split mode (#11): one layer's experts in VRAM

    flock /tmp/krata-gpu0.lock ./run/run_split.sh <binary> <label> <ACTIVE_MOE flag 0|1> <N>

`run/run_split.sh` exports `STRATA_Q36_GPU_EXPERT_LAYERS=<N>` and calls `serve_one.sh` with the binary, label and flag. `run/run_split_c.sh`
is the interleaved session used for the table in results.md (unmodified, then N=1 on, then N=1 off). The patch in this
folder includes the split code; the binary for it is built from the same tree.
