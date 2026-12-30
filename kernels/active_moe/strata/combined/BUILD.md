# Combined build: cpu-path + fast-load + gpu-weights + layer-major

One patch series on Strata 0.1.62 (commit `58ee322`). Results and the slots-with-layer-major sweep: [`../../combined.md`](../../combined.md).

| Order | Patch | What it adds |
| --- | --- | --- |
| 1 | `strata-cpu-path.patch` | NUMA first touch of the expert arena |
| 2 | `strata-fast-load.patch` | 12-thread expert fill |
| 3 | `strata-gpu-weights.patch` | `STRATA_Q36_FREE_PACKED` and the resolved split code |
| 4 | `strata-layer-major.patch` | `STRATA_Q36_LAYER_MAJOR`, rebased onto 3 |

`series` lists the patches in order. Patch 4 is not the one from PR #96: that one was made on top of patches 1 and 2 only and conflicts with
patch 3 at `stream_done` (`git apply` fails at `q36_engine.cu:2382`). The conflict had two parts, both resolved here:

- `stream_done` uses `stream_pos % n_stage` (gpu-weights) and returns early inside a layer-major layer (layer-major).
- `stream_take` in a layer-major layer returned `stage[stream_pos % 2]`; it is now `% n_stage`, so it stays right when the split mode uses one
  staging buffer (`STRATA_Q36_GPU_EXPERT_LAYERS`). With automatic slots `n_stage` is 2, so nothing changes there.

Patch 3 already creates `q36_active_moe.cu` and `.hpp` and edits the cmake file, so patch 4 touches only `q36_engine.cu`.
All four switches default to off: with no environment variable set, the engine runs the stock code path.

## Commands (GPU host, verified from a fresh copy on 2026-11-20)

    git clone --no-hardlinks <strata repo> Strata && cd Strata && git checkout 58ee322
    sh <krata>/kernels/active_moe/strata/combined/apply.sh .        # applies the series, stops at the first failure
    sh <krata>/kernels/active_moe/strata/combined/build.sh .        # about 6.5 minutes with nice; binary: build/strata

Verification: a new clone at `58ee322`, `apply.sh` (all four apply, no fuzz), the tree compared with the tree that was built and benchmarked
(`diff -r` clean apart from `__pycache__`), then `build.sh` from that fresh tree: 132 of 132 steps, 6 min 20 s, binary of 92,244,112 bytes, the same
size as the benchmarked one (the bytes differ, as for any rebuild: paths and ids).

`build.sh` is the configure line of the other patches' notes (CUDA architecture 86, Ninja, native experts, Q6_K experts) with the toolchain from
`~/megakernels/prototype/env.sh`.

## Run

`run/serve.sh OUTDIR LABEL ENGINE PORT [engine args]` starts the Strata front end on node 0 with the engine (`COMBINED` is the folder that
holds `Strata/`, default `~/krata-work/combined`). Environment variables reach the engine. Under `bench/managed.py`:

    env STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 sh run/serve.sh OUT A <binary> 8230 --mtp 1 --expert-vram 3.0

`--expert-vram X` is the GiB for the experts including the 1.10 GiB staging buffers, so slots per layer = (X - 1.10) / 0.0732 (one slot per layer
on all 40 layers is 75 MiB); `X = 0` is no slots; with no `--expert-vram` the engine picks 18 slots, and the most it gives is 21 (it keeps a
768 MiB reserve).

- `run/bench_prefill_greedy.py`: `paired.py --bench-script` that adds the md5 of a fixed long prompt's greedy completion (`prefill_greedy_md5`).
- `run/sweep.py`: one engine start: decode (cold and second request), prefill at two sizes, and the largest layer-major prompt by bisection, read from the
  engine log lines `layer-major prompt: N tokens` and `layer-major buffers ... do not fit`.
- Paired runs: `python bench/paired.py --baseline "env sh run/serve.sh ..." --variant "env STRATA_... sh run/serve.sh ..." --ready-url ...`
  with `--bench-script bench/bench_greedy.py` for the decode text md5.

Evidence of every run (paired reports and run JSON, sweep JSON, engine placement lines): [`evidence/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/strata/combined/evidence).

## Start a server with the best setting

Run from `kernels/active_moe` on the GPU host (GPU 0, node 0). `serve.sh` writes the front-end config (the launch record's model arguments plus
`--kv q4_0 --pool-workers 11`, and the MTP flags because `--mtp 1` is given) and then runs the front end under
`numactl --cpunodebind=0 --membind=0` with `STRATA_NUMA_POOL=0`; the engine inherits that placement. The environment variables reach the engine.

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
    env STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1         sh strata/combined/run/serve.sh ~/krata-work/combined/out/best best         ~/krata-work/combined/Strata/build/strata 8230 --mtp 1 --expert-vram 3.0

The server answers on `http://127.0.0.1:8230/v1` when `http://127.0.0.1:8230/v1/models` responds (about 25 s). To run it for a benchmark, put the same
`env ... sh ...` line after `bench/managed.py --gpu 0 --server "..." --ready-url http://127.0.0.1:8230/v1/models -- <bench command>`, so the GPU lock and the teardown are handled.
