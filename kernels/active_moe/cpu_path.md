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

## Follow-up (cpu-path-followup): interleave, llama.cpp settings, MTP, pool sync

All runs: 3050 (GPU 0) under `flock` on `/tmp/krata-gpu0.lock`, 7 runs of 256 decode tokens (`bench_server.py`), plus two
greedy runs per server start. Same-session baselines. Logs: [`strata/cpu-path/followup/`](strata/cpu-path/followup/).
Host drift is large: the unmodified build measured 24.3, 26.9 and 26.4 tok/s in three sessions, so only same-session
rows are compared.

### 1. `numactl` on the unmodified build (session s1)

| Run | Decode tok/s (min to max) | Prefill tok/s |
| --- | ---: | ---: |
| unmodified, first | 24.26 (24.15 to 24.27) | 149.5 |
| `numactl --interleave=all` | 35.46 (35.25 to 35.48) | 149.4 |
| `numactl --cpunodebind=0,1 --interleave=all` | 35.12 (35.10 to 35.13) | 149.5 |
| patched (NUMA first touch), same session | 39.90 (39.88 to 39.92) | 147.1 |
| unmodified, last in the session | 26.86 (26.80 to 27.31) | 148.6 |

Interleaving the pages alone gives +40% to +46% over the unmodified build of the same session and reaches about 89%
of the patched speed. It is a one-line user-level change that needs no code, but it does not reach the patched build,
so the patch stays worth having.

### 2. llama.cpp settings (`--n-cpu-moe 30`, same host, `llama serve`, 9d25e0014 build)

| Setting | Decode tok/s (min to max) | Prefill tok/s |
| --- | ---: | ---: |
| default | 26.70 (26.60 to 26.74) | 217.8 |
| `--numa distribute` | 26.21 (26.13 to 26.23) | 169.9 |
| `numactl --interleave=all` | 26.54 (26.53 to 26.56) | 206.4 |
| `-t 12 -tb 12` | **27.44** (27.43 to 27.46) | 218.1 |
| `-t 24 -tb 24` | 26.64 (26.59 to 26.72) | 218.6 |
| `-t 48 -tb 48` | 19.70 (14.71 to 24.58) | 217.6 |

Best llama.cpp setting: `-t 12 -tb 12` at 27.44 tok/s. Default NUMA placement and thread count 24 are within 3% of it,
and 48 threads is unstable. The earlier 25.4 tok/s figure was a lower session, so the fair llama.cpp number is 27.4.
Strata patched is 38 to 40 tok/s in the same host state (about 1.4 times llama.cpp at its best).

### 3. Stack with MTP (`--mtp 1`, drafting on, patched build)

| Run (same session) | Decode tok/s (min to max) | Prefill tok/s | Notes |
| --- | ---: | ---: | --- |
| patched, MTP off | 38.30 (37.95 to 38.32) | 149.1 | |
| patched, MTP 1 | **44.48** (44.19 to 44.56) | 145.5 | drafts accepted 107 of 149 in the sampled decode lines (72%) |
| unmodified, MTP off | 26.35 (26.12 to 26.38) | 148.4 | |

MTP 1 gives +16% on top of the patch. Greedy text of the benchmark prompt is identical for patched+MTP and patched
without MTP (same md5 `23bd6edb`, both greedy runs of both). Two details for anyone repeating it: the launch config needs
`drafting` set to `mtp` (the `--mtp 1` argument alone gave `drafts accepted 0 of 0`), and the engine log line
`MTP block loaded` appears with drafting off too.

### 4. The two pool synchronisations per layer

`STRATA_POOL_SYNC=1` (env-gated timers in `ExpertPool::run_phase`, same binary family as the patch), averaged per CPU
layer call over 102,480 calls:

| Phase | Wait for workers to park before | Work (host drain and wait for done) | Re-park after |
| --- | ---: | ---: | ---: |
| 5, gate/up rows | 0.0001 ms | 0.1868 ms | 0.0003 ms |
| 6, down rows | 0.0002 ms | 0.1270 ms | 0.0003 ms |

The synchronisation part is about 0.001 ms per layer, far below the 0.05 ms threshold, so no spin-wait variant was
tried. The remaining 0.31 ms of the pool time is the work itself (the host's drain plus the wait for the last worker
to finish). This timer does not split the tail imbalance from the bandwidth time. Pool call with the timers on: 0.325 ms
per layer, the same as before. Decode with the timers on: 38.02 tok/s, against 38.70 without them in the same session.

### 5. Greedy output across server starts (open)

The benchmark prompt gives different greedy text on different server starts, with the unmodified build too. Hashes
seen (first greedy run of each start, all in `evidence/`):

- `23bd6edb` in 15 of the 20 Strata server starts (unmodified, patched, interleaved, MTP, timers, from both sessions).
- `eed530c0` in one unmodified start (s1-unmod2).
- `ce988993` in one patched start (t4-numa2).
- Earlier sessions: `ff3e53e2` (unmodified), `3ccdf0e0` (timers), `85da18a9` (first placement attempt).

Inside one server, the two greedy runs always matched. So the divergence is set when the server starts, not per request.
I did not find the cause. Hypotheses that fit the pattern and are not yet tested: uninitialised device memory
(`cudaMalloc` buffers that are read before they are written, for example in the hybrid staging or merge buffers) or a
race in the pool's scratch use between runs. A `compute-sanitizer --tool initcheck` run over model load would settle the
first one, but it was too slow to try inside this task.

### Not done

- The 0.31 ms of pool work per layer (about 49 GB/s) is still below the 66 GB/s two-node ceiling. A cheaper next step
  would be to time the tail (last worker done) separately from the drain.
- Greedy determinism across server starts (section 5).
