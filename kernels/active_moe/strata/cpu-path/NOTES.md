# CPU expert path: patch notes, build and evidence (issue #59)

Base: Strata 0.1.62 source at `58ee322` (`~/megakernels/Strata`, copied to `~/krata-work/cpu-expert-path/Strata` on
`runner-MS-7C91`). The patch is `strata-cpu-path.patch` (one file: `engine/src/qwen35/q36_engine.cu`). Apply with
`git apply` in a Strata checkout at `58ee322`. The shared Strata tree, the installed Strata and Docker were not touched.

## What the patch does

1. **Phase timers (`STRATA_CPU_PHASE=1`, measurement only).** In `moe_hybrid_cpu` the host time of each CPU layer is split
   into: the wait for the router ids (`route`), job build and activation quantization (`jobs`), the pool call (`pool`,
   with its gate/up, activation quant and down parts from the pool's own counters), and the enqueue of the H2D copy and
   the merge kernel (`enq`). A pair of CUDA events on the engine stream (after the shared expert, after the merge) gives
   the GPU span per layer (`gpu`). The totals print once at exit. With the variable unset nothing extra runs except one
   `getenv` per engine construction.
2. **NUMA first touch of the host expert copy.** The hybrid-mode host copy of the experts (`hblobs`, 18.75 GiB on this
   host) was allocated with `cudaHostAlloc` and zeroed by the host thread. Measured: every sampled page of that arena
   sits on NUMA node 1 (`strata-q36 placement` line, `evidence/runs/engine-numa1.log`), so the node-0 slice of the pool
   (12 threads) read all its experts from the other node. The fix:
   - the arena is `posix_memalign`ed (pageable, untouched);
   - `place_layer_pages` runs, per layer, one thread per NUMA slice, pinned to that slice's first core (the pool's plan),
     which zeroes the pages of its own rows using `strata::core::detail::numa_slice_ranges` (the same page rule the
     file-backed complement already uses);
   - `cudaHostRegister` pins the arena afterwards, so the copies stay pinned and the pages keep their nodes;
   - the pool is created before the arena (its NUMA plan is needed for the placement).
   The arithmetic is unchanged: the same blobs are written by `expert_blob` into the same offsets; only the physical
   pages move.

Diagnostic output for the placement (page node sampled every 16 KiB, per layer, only with `STRATA_CPU_PHASE` set):
`evidence/runs/engine-numa2p.log` shows about 50/50 pages on nodes 0 and 1 after the change, `engine-numa1.log` (the
first attempt, `cudaHostAlloc` plus first touch by pinned threads) shows all pages on node 1.

## Runs (all under `flock -w 120 /tmp/krata-gpu0.lock`, 3050 = GPU 0, `serve_cpu.sh`, port 8110)

- `run/serve_cpu.sh <binary> <label> <port> [ENV=VAL]`: starts the engine from `~/krata-work/cpu-expert-path/bin/`,
  waits for `/v1/models`, runs `greedy.py` twice (second run in the same server, for determinism), then the 7-run
  `bench_server.py`, then stops. `run/one.sh` retries until the lock is taken.
- Logs per run: `evidence/runs/` (`bench-*.json`, `greedy-*.txt`, `engine-*.log`, `server-*.out`, `cfg-*.json`).
  `evidence/out-*.log` have the `uptime` and `nvidia-smi` clock lines before and after each run.
- Binaries: `strata-unmod` (58ee322, no patch), `strata-phase` (patch with the timers; placement is the old one),
  `strata-numa` (timers + pinned-arena placement, the first attempt), `strata-numa2` (final patch). The final build was
  rebuilt after moving the helper functions above their doc comment (text only, no code change); the rebuild compiled
  cleanly, but the numbers are from the build before that move.

## Results (decode tok/s, 7 runs of 256 tokens; prefill tok/s of the same run)

| Run | Binary | Timers | Decode tok/s (min to max) | Prefill tok/s |
| --- | --- | --- | ---: | ---: |
| base1 | unmodified | off | 26.74 (26.35 to 27.01) | 148.5 |
| base2 | unmodified | off | 24.20 (24.09 to 24.21) | 149.4 |
| base3 | unmodified | off | 24.08 (23.99 to 24.12) | 149.5 |
| base4 | unmodified | off | 23.91 (23.74 to 23.91) | 149.5 |
| phase1 | timers, old placement | on | 26.45 (26.31 to 26.52) | not kept |
| numa1 | first placement attempt: pinned arena, first touch by pinned threads (no effect, see below) | on | 26.44 (see `evidence/runs`) | not kept |
| numa2p | timers + NUMA placement | on | 37.87 (37.66 to 37.88) | 147.4 |
| numa2 | NUMA placement | off | 38.38 (38.17 to 38.43) | 149.0 |
| numa3 | NUMA placement | off | 38.38 (38.26 to 38.41) | 149.1 |
| numa4 | NUMA placement | off | 38.73 (38.59 to 38.74) | 147.3 |

The unmodified build varied between sessions (26.74 first, then 23.9 to 24.2). The 1-minute load average at the start
of the runs ranged from 2.9 to 21.7 (other workers' jobs), and the tok/s does not follow it (base2 at load 2.9 gave 24.2,
base3 at load 19.7 gave 24.1). The drift is not explained. Every comparison uses baselines from the same session: base3,
numa3, base4, numa4 ran in one queue, in that order, and base2 and numa2 were run just before them.

Per-phase split per CPU layer call (decode; `CPU PHASE` lines in `engine-phase1.log` and `engine-numa2p.log`; 92,240
calls, prefill chunks do not take this path):

| ms per call | Before (phase1, old placement) | After (numa2p, NUMA placement) |
| --- | ---: | ---: |
| (a) wait for router ids (host spin on the D2H event) | 0.177 | 0.184 |
| (b) job build and activation quant (host) | 0.008 | 0.006 |
| (c) pool call, total | 0.618 | 0.330 |
|     gate/up rows | 0.369 | 0.195 |
|     activation quant of the intermediate (host, serial) | 0.010 | 0.009 |
|     down rows | 0.238 | 0.126 |
| (d) enqueue of the H2D copies and the merge launch | 0.019 | 0.017 |
| GPU span: shared expert done to merge done (events) | 0.617 | 0.326 |

## Greedy output

The benchmark prompt (`greedy.py`, 256 tokens, first greedy run of each server start) gave
`23bd6edb1e7edae6a72c78ff8c534fda` in 7 of 10 server starts: base2, base3, base4 (unmodified), numa2p, numa2, numa3,
numa4 (patched). Three starts gave something else: base1 (unmodified) `ff3e53e2df993fdf11a6aeedb891a537`, phase1
(timers) `3ccdf0e0991ee03f8d8be002ec9631d9`, and numa1 (the first placement attempt) `85da18a97a47a1d5e4484dfe2df0e782`.
base1 is the unmodified binary, so the engine's greedy output is not stable across server starts with or without this
patch; the cause was not found. Inside one server the two greedy runs matched in every run that has two (base3, base4,
numa3, numa4). The patch changes where memory lives, not the arithmetic, so the expected output is the same as before;
`evidence/SUMMARY.md` lists all hashes.

## Not done, and why

- The router-id wait (a), 0.18 ms per layer, is GPU work (attention and the router of the layer) that the host waits for.
  It is not a host cost, so the CPU side cannot shrink it.
- The pool phases: gate/up moves about 9.4 MB and down about 6.4 MB per layer (sizes from the profile), which is about
  48 GB/s together. The profile's ceiling with both nodes is 66 GB/s, so at most about 0.1 ms per layer is left in the
  pool. The two `run_phase` synchronizations per layer were not measured separately (the pool times only `run()`'s
  three phases), so their share is unknown.
- No test in the Strata tree was run or changed. The patch touches only the engine source.
