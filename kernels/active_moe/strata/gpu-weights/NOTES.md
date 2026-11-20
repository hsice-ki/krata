# What is in the 5,000 MiB of weights, and freeing the packed decode copies (issue #82)

Scope: the device memory `load()` allocates for the GGUF tensors on the RTX 3050 (GPU 0), single socket (node 0), Qwen3.6-35B-A3B-UD-Q4_K_XL,
`--mtp 1`, `--pool-workers 11`, `--max-context 4096`. Summary and the table in context: [`../../vram.md`](../../vram.md), section 7.

Patches (all against Strata 0.1.62 at `58ee322` with the cpu-path and fast-load patches applied, in that order):

- [`strata-gpu-weights.patch`](strata-gpu-weights.patch): the whole change in one file. It carries the active-moe split code (`STRATA_Q36_GPU_EXPERT_LAYERS`),
  the allocation trace and the switch below. It is the only patch that applies after fast-load (see "Base" below).
- [`strata-free-packed.patch`](strata-free-packed.patch): only the switch, against the trace state (the file as it is after the trace patch).
- [`../vram/strata-vram-trace.patch`](../vram/strata-vram-trace.patch): the trace (checkpoints and per-allocation lines), against the active-moe state.

## Base

`strata-active-moe.patch` does not apply after `strata-fast-load.patch` (`git apply` fails at `q36_engine.cu:1291`). Two hunks were applied by hand:
the `n_stage` member (staging buffers, 1 in split mode) and the host arena size loop in `place_experts`
(`for (size_t li ...) if (!all_res(li)) host += ...`). The result is `strata-gpu-weights.patch`; it applies to the cpu-path + fast-load tree and
reproduces the built `q36_engine.cu` byte for byte. Nothing else in the tree was changed.

## Switch: STRATA_Q36_FREE_PACKED=1 (default off)

The engine makes a packed decode copy of every Q8_0 matrix whose shape the packed MMVQ takes (`STRATA_Q8_PACKED`, set to 1 by default in
`q36_engine.cu`). The copy is read by the decode MMVQ (and the MTP verify) only. Prompt chunks of more than 8 tokens dequantize the GGUF-layout
copy (`gemm.native`), so they never read the packed one. With the switch set, `place_experts` gives the packed copies back before the expert placement, with the same
code that already does it when every expert would fit (`cudaFree` and unregister). The VRAM then goes to the expert slots or the resident layers.
Decode runs the GGUF-layout kernels for those matrices. The existing `STRATA_Q36_KEEP_PACKED=1` still keeps them.

## Result (measured; fast protocol, `bench/paired.py`, A-B-A in one session, node 0, every host gate valid)

Greedy md5 is over the 256-token greedy completion of the decode prompt (`bench/vram/greedy.py`). The current build (A) gives `23bd6edb` in every run.

| Pair | B variant | Placement in B | Decode tok/s, A mean to B | Prefill tok/s, A mean to B | Greedy md5 of B | Verdict |
| --- | --- | --- | ---: | ---: | --- | --- |
| 1 | packed freed, `STRATA_Q36_GPU_EXPERT_LAYERS=5` | 5 of 40 layers fully resident (2.27 GiB), the rest 0 slots | 32.47 to 37.73 (+16.2%) | 145.8 to 155.4 (+6.6%) | `bdae485c` (differs) | reliable, drift 0.46% |
| 2 (rerun) | packed freed, auto | 18 of 256 experts per layer in VRAM on all 40 layers (1.32 GiB) | 32.34 to 49.33 (+52.5%) | 145.9 to 144.5 (-1.0%) | `954157bf` (differs) | reliable, drift 0.74% |
| 3 (rerun) | packed freed, placement pinned | 0 slots, as A (`--expert-vram 0`) | 32.53 to 33.24 (+2.2%) | 145.8 to 145.7 (-0.1%) | `23bd6edb` (same) | reliable, drift 0.09% |

Engine start (managed `server_launched` to `server_ready`): 25 to 26 s in all pairs, so freeing does not slow the start.

Reading the table:

- Freeing the packed copies alone, with the placement unchanged, keeps the greedy text and the prefill speed. Decode is +2.2% in one session.
- The freed VRAM is worth most as expert slots on every layer (pair 2, +52.5%), not as five resident layers (pair 1, +16.2%), per GiB spent. Both
  change the expert split, so both change the greedy text. Both texts are coherent; the first differences are near-ties ("input" against "current").
- The requirement "greedy output identical" holds only for the placement-pinned variant (pair 3). The gains need a placement change, so the owner has
  to accept a different greedy text for them.
- Prefill: unchanged with the placement pinned. Slots: -1.0%. Five resident layers: +6.6% (the prompt path streams fewer layers).

Not reliable, not used: the first attempts of pair 2 and pair 3 (drift 3.77% and 3.73%, the host was shared). Their reports are in
`evidence/unreliable/`.

## Evidence

- `evidence/load-alloc-trace.txt`: the traced load (one start, STRATA_VRAM_TRACE=1): the checkpoints and the 785 allocation lines.
- Table: `bench/vram/alloc_table.py evidence/load-alloc-trace.txt` (the same table as in `vram.md`).
- `evidence/pair-1`, `evidence/pair-2`, `evidence/pair-3`: per run bench JSON, greedy text, `report.json` and the front-end logs of each start.
- `evidence/placement.txt`: the placement lines of every start (the engine logs are appended by each start).

## Tools

- `bench/vram/alloc_table.py`: the table from a traced engine log.
- `bench/bench_greedy.py`: the `--bench-script` for `paired.py` that also records the greedy md5 in the JSON.
- `run/serve.sh`: writes the front-end config for a binary (from the launch record, read only) and starts the front end on node 0. Used
  under `bench/managed.py`, for example:

      python bench/managed.py --gpu 0 --timeout 600 --lock-wait 300 \
        --server "sh strata/gpu-weights/run/serve.sh OUT A /path/strata-engine 8210 --mtp 1" \
        --ready-url http://127.0.0.1:8210/v1/models -- python bench/vram/greedy.py http://127.0.0.1:8210

  The B variant prefixes the server command with `env STRATA_Q36_FREE_PACKED=1` (or the split variable) in `paired.py --variant`.

## Not done

- Freeing the prefill-only copies (group A, 1974 MiB): prefill reads them (the prompt dequantizes the GGUF layout), so a free needs either a
  re-upload for every prompt (about 1.8 GB over PCIe each time, not measured) or a packed prompt kernel (not written). Not done.
- Duplicate router, 82 MiB: the prompt path runs `f32mm(L.router)`, which is the first 256 rows of `router_ext`. Pointing it at `router_ext`
  should give the same numbers and free the copy (not tested). Not done (small).
- Allocation granularity, 498 MiB: one cudaMalloc per tensor rounds each to 2 MiB. One slab with exact offsets would return about 480 MiB with no change
  in arithmetic. Not done; the largest remaining item.
- `token_embd` stays on the GPU (issue #81).
