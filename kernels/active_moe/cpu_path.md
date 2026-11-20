# CPU expert path on the RTX 3050 (issue #59)

Scope: the CPU half of a decode token, Qwen3.6-35B-A3B-UD-Q4_K_XL, Strata 0.1.62 source build (`58ee322`). Starting point is [`profile.md`](profile.md) (PR #58): 0.68 ms of GPU idle per CPU layer. Patch, run scripts and logs: [`strata/cpu-path/`](strata/cpu-path/NOTES.md).

## Where the time goes (step 1: instrumented)

Per CPU layer call, decode only, host and GPU timers from `STRATA_CPU_PHASE=1` (one run each, same binary family):

| ms per call | Before | After the NUMA fix |
| --- | ---: | ---: |
| (a) wait for the router ids | 0.177 | 0.184 |
| (b) job build, activation quant | 0.008 | 0.006 |
| (c) pool call, total | 0.618 | 0.330 |
| &nbsp;&nbsp;gate/up rows | 0.369 | 0.195 |
| &nbsp;&nbsp;activation quant of the intermediate | 0.010 | 0.009 |
| &nbsp;&nbsp;down rows | 0.238 | 0.126 |
| (d) enqueue of H2D copies and merge launch | 0.019 | 0.017 |
| GPU span, shared expert done to merge done | 0.617 | 0.326 |

Reading: the GPU idle gap is the pool call (c). The router-id wait (a) is GPU work (attention and router) that the host waits
for, so it is not a host cost. Enqueue (d) and the job build (b) are below 0.02 ms.

The cause of the pool time was memory placement, not the kernel. The host expert copy (18.75 GiB) was allocated with
`cudaHostAlloc` and zeroed by the host thread. Every sampled page of it sat on NUMA node 1. The pool's node-0 slice
(12 threads) therefore read its half of every expert from the other socket. Reading `strata-q36 placement` lines from
the engine log gave the page counts per node.

## What changed (step 2: the biggest piece)

1. **First touch by the NUMA slices.** The host copy is `posix_memalign`ed, each layer's pages are first touched by one
   thread per pool slice (pinned to that slice's node), with the page rule the file-backed complement already uses
   (`numa_slice_ranges`). Then `cudaHostRegister` pins the arena in place. The pool is created before the arena, since
   its NUMA plan is needed. Arithmetic is unchanged.

Result: pages split about 50/50 between nodes (`engine-numa2p.log`); pool time 0.62 to 0.33 ms per layer.

Attempted and dropped: keeping the `cudaHostAlloc` arena and touching it from pinned threads. The driver had already
faulted those pages in on node 1, so the placement did nothing (`engine-numa1.log`, 26.44 tok/s).

## Whole model (decode tok/s, 7 runs of 256 tokens, same-session baselines)

| Build | Runs | Decode tok/s | Prefill tok/s |
| --- | --- | ---: | ---: |
| unmodified 58ee322 | 3 sessions | 24.20, 24.08, 23.91 | 149.4 to 149.5 |
| first NUMA attempt (pinned) | 1 | 26.44 | not kept |
| NUMA first touch | 3 | 38.38, 38.38, 38.73 | 147.3 to 149.1 |

About +59% decode. Prefill chunks (more than 32 rows) do not use this path (`hy_rows` in `q36_engine.cu`), and its numbers are
within noise.
The unmodified build also varied between sessions (26.74 once, 23.9 to 24.2 in three). Each comparison has its own
baseline in the same session.

Per-layer saving is 0.29 ms, times 40 CPU layers, about 11.7 ms of the roughly 15.5 ms per token gained. The rest was not
measured.

## Greedy output

Benchmark prompt, first greedy run per server start: the same md5 in 7 of 10 starts. The other three starts differ, and one
of them is the unmodified binary (base1), so the engine's output is not stable across server starts. Two greedy runs in one
server always matched. The patch changes only where memory lives, so the arithmetic is the same as before. Details and
hashes: [`strata/cpu-path/evidence/SUMMARY.md`](strata/cpu-path/evidence/SUMMARY.md).

## Not done

- The remaining pool time, 0.33 ms per layer, moves about 15 MB at about 46 GB/s. The profile's two-node ceiling is 66 GB/s,
  so up to about 0.1 ms per layer may remain. The two synchronisations per layer (`run_phase`) were not timed separately, so
  their share is unknown.
- Router-id wait (0.18 ms per layer) is GPU time; it needs a GPU-side change, not a CPU one.
- No Strata test was run or changed; the patch touches only `engine/src/qwen35/q36_engine.cu`.
