# How long one benchmark takes, and why

One full benchmark of our engine, timed phase by phase, on an otherwise idle host (no workers running, no other GPU
job). Raw data: [`bench/timing/full/`](bench/timing/full/) and [`bench/timing/fast/`](bench/timing/fast/). Summary
tool: [`bench/timing/summarize.py`](bench/timing/summarize.py). The runs went through
[`bench/managed.py`](bench/managed.py), which wrote the phase timeline.

Engine: krata-patched Strata 0.1.62 build, `--mtp 1`, 11 pool workers, one CPU socket (node 0), RTX 3050,
`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, 4k context, 2026-11-20.

## One full benchmark: 257 s (4 min 17 s)

The protocol used so far: engine start, 2 greedy runs, 1 decode warm-up and 7 timed decode runs (256 tokens), 1 prefill
warm-up and 7 timed prefill runs (about 2,400 tokens), stop.

| Phase | Seconds | Share |
| --- | ---: | ---: |
| Waiting for the GPU lock | 0.0 | 0% |
| Engine: process and front end start | 1.4 | 0.5% |
| Engine: load the GPU weights (4.4 GiB) | 3.3 | 1.3% |
| **Engine: place the experts in pinned host memory (18.75 GiB)** | **27.1** | **10.6%** |
| Engine: warm-up | 3.6 | 1.4% |
| Engine: rest of start-up | 0.6 | 0.2% |
| Greedy runs (2 x 8.7 s) | 17.5 | 6.8% |
| **Decode requests (8 x 8.6 s)** | **68.9** | **26.8%** |
| **Prefill requests (8 x 16.4 s)** | **131.3** | **51.1%** |
| Teardown, with a check that nothing is left | 2.8 | 1.1% |
| Probes and bookkeeping | 0.3 | 0.1% |
| **Total** | **256.9** | |

Result: 32.46 tok/s decode, 145.95 tok/s prefill. `managed.py` exited 0 and the check afterwards found no process of
ours and no GPU memory held (only the two desktop processes).

## Why it takes this long

**1. 78% of the time repeats a measurement that does not change.** The 7 timed decode runs took 8.607 to 8.618 s each
(spread 0.13%), and the 7 timed prefill runs took 16.417 to 16.419 s each (spread 0.01%). The warm-up runs add nothing
either: the engine already warms itself up in 3.6 s. The decode and prefill requests cost 200 s and carry the information
of about 25 s. The prefill requests alone are 51% of the whole run: each one streams 98 GB of experts over PCIe
([`prefill_profile.md`](prefill_profile.md)), which takes 16.4 s every time.

**2. Engine start is 36 s, and 27 s of it is the expert placement, which barely uses the machine.** During the placement
(`bench/timing/full/vmstat-load.txt`) the host was 97% idle: the CPU was busy about 3% of its 48 threads, which is one
or two cores. Free memory fell by about 1 GB per second, which looks like one thread faulting in and copying pages into the
pinned arena (the engine's copy loop was not inspected). Nothing in that phase is limited by memory bandwidth (the CPU reads at 34 GB/s per socket) or by the disk.

**3. Each load evicts part of the model file's own cache, so the next load reads from the NVMe drive.** The arena needs
about 20 GB on node 0. The kernel made room by dropping 8.3 GB of page cache during the full run's load (cache fell from
32.7 to 24.2 GB). In the next run, 8.2 GB came back from disk (32 of the 45 seconds of that load had disk reads above
50 MB/s; the placement took 33.6 s instead of 27.1 s, and the whole start 43 s instead of 36 s). The model file is
22.9 GB and node 0 has 31.8 GB, so file cache and arena do not fit together. Restarts alternate between a warm and a
cold start.

**4. The time per benchmark multiplies.** A step that compares settings runs several configurations, each with its own
engine start. One worker's session in the logs (VRAM audit): 12 runs started between 13:13 and 14:14, which is 61 minutes
or 5.1 minutes per run. Two of the 12 failed to start and were retried, and the longest gap between two runs was 8 min
52 s (13:49 to 13:58), probably the GPU lock (the job script retries until it gets the lock; the wait itself was not logged). A full run was 3.6 to 5 minutes; a screening
run (decode only, 3 runs) was 1.3 to 2.3 minutes.

**5. One GPU and one CPU socket cannot be shared.** Workers take turns on one lock. More workers add queueing, not
speed. A benchmark is also CPU-bound (the expert math), so any other busy process disturbs it, which is why the lock
has to cover CPU-heavy work too.

**6. Earlier harness problems that added minutes** (fixed by `managed.py`): a hung `nsys` session held the lock for
31 minutes, benchmark servers were left running, and background watchers stacked up.

## The fast protocol, measured: 80 s

Same engine, same settings: 1 greedy run, 1 decode run, 1 prefill run, no warm-up runs.

| Phase | Full protocol | Fast protocol |
| --- | ---: | ---: |
| Engine start (to ready) | 36.0 s | 43.1 s (cold file cache, see point 3) |
| Greedy runs | 17.5 s (2) | 8.7 s (1) |
| Decode | 68.9 s (8 requests) | 8.5 s (1) |
| Prefill | 131.3 s (8 requests) | 16.4 s (1) |
| Teardown | 2.8 s | 2.8 s |
| **Total** | **256.9 s** | **79.8 s** |
| Decode tok/s | 32.46 | 32.61 (+0.5%) |
| Prefill tok/s | 145.95 | 145.90 (-0.03%) |

The fast protocol is 3.2 times shorter and gives the same numbers within 0.5%. At the fast protocol's 80 s, 54% is
the engine start.

What it does not remove is the noise between sessions, which is larger than anything inside a session: earlier
unmodified baselines moved by 1.8% to 5% from one session to the next (for example 24.21 and 24.64 tok/s for the same
build), and runs on a busy host showed 3% between the fastest and slowest of 7 requests. This idle-host run is the best
case. Repeating a request inside a session does not help against that; running the baseline and the variant back to back
in the same session does.

## What would cut it further (the saved time in the last column is an estimate unless marked)

| Change | Saves per benchmark | Basis |
| --- | ---: | --- |
| Use the fast protocol for screening and for final numbers, with a baseline run next to each variant | **177 s measured** (257 to 80) | this report |
| Decode-only screening (skip the prefill request and the greedy repeat) | about 25 s more | 16.4 s + 8.7 s, measured phases |
| Skip prefill unless the change affects prefill | 16.4 s per run | measured |
| Shorter prefill probe: 1 chunk (about 512 tokens, 3.2 s of PCIe) for changes that do not touch the chunk loop | about 13 s | PCIe-bound, scales with chunks (profile) |
| Fill the expert arena with several threads instead of one | 20 to 25 s per start | the host was 97% idle during placement; copy speed of one thread is about 1 GB/s; the gain is a guess until measured |
| Keep node 0 free of other memory use, or lock the model file's cache, so loads stop re-reading the disk | 6 s per start | the 33.6 s against 27.1 s placement |
| Keep the arena in shared memory across restarts (#79) | up to about 25 s per start | removes the copy; unmeasured |
| Change cheap settings without a restart (MTP depth and similar) | a whole start (36 to 43 s) per variant | needs engine changes |
| Run the benchmark in one persistent engine for several variants of the same placement | the same | same |
| Larger prefill speedups: layer-major order (#84) | prefill request 16.4 s becomes about 4 to 5 s (estimate in the profile) | profile |

Combined (estimates, built from the measured phases): the fast protocol with a multi-threaded arena fill would take about
55 to 60 s instead of 257 s, and about 40 s for a decode-only screening run.

## Limits of this report

- One idle-host session each for the full and the fast protocol. Between-session noise was not remeasured here.
- The multi-threaded placement and shared-memory arena savings are estimates; the timeline only shows the host is idle
  during the placement, not what the engine's copy loop is doing internally.
- The worker-session numbers (12 runs, 61 minutes) come from the probe timestamps of one worker's runs
  (`vram-audit/out/probe-*.txt` on the host, not copied into the repo).
- The `--pool-workers 11` setting was passed, but the engine log says "12 CPU threads". Not investigated.

## Faster engine start: the placement on several threads (issue #90)

Measured, not estimated. Full write-up, patch and raw data: [`strata/fast-load/`](strata/fast-load/NOTES.md).

The placement was one thread. One cold start, timed per piece: first touch of the 18.75 GiB arena 13.7 s, read of the GGUF
mapping 8.7 s (disk), copy from the mapping 4.5 s, `cudaHostRegister` 2.3 s. One thread at 0.8 to 1.0 core during the
placement (per-thread CPU sampler); the host was otherwise idle. The patch (`strata-fast-load.patch`) fills the arena with
12 threads on node 0, each zeroing and copying its own experts (the bytes are the same).

Engine start, `server_launched` to `server_ready`, 3 starts each, alternating, one session, node 0 only:

| Cache | Baseline (cpu-path NUMA), s | Patched (12-thread fill), s | Change |
| --- | ---: | ---: | ---: |
| Cold (file dropped before the start) | 53.3 (53.6, 53.1, 53.1) | 25.6 (25.1, 25.1, 26.6) | -27.7 s |
| Warm (file read before the start) | 41.6 (41.6, 41.6, 41.6) | 20.4 (22.1, 19.0, 20.1) | -21.2 s |

Decode tok/s, one decode request per start: 32.47 to 32.44 (cold) and 32.58 to 32.54 (warm). Greedy output of the benchmark
prompt: the same MD5 in all 12 starts. Caveat: every start had a 1-minute load above 2 (2.2 to 7.4, a shared host), so
by the protocol's rule all 12 are discarded; they are reported with that caveat. One start at load 1.48 gave 19.1 s and
32.46 tok/s.

Disk: the cold start reads the whole 22 GB file once (22.0 GB with the baseline and with the patch). 12 threads read the
GGUF at about 1.85 GiB/s, and the disk alone gives 1.7 to 2.2 GiB/s, so the cold placement is now close to disk speed.
Warm starts still read 7.6 to 9.9 GB from disk: the 18.75 GiB arena and the file cache do not fit on node 0 together, so
the kernel evicts the first layers. Transparent huge pages and `MADV_WILLNEED` read-ahead were tried and did not help
(fill 12.1 s and 11.5 s against 11.5 s). The warm re-read is not fixed.

## The paired comparison and the idle-host gate (issue #89)

Tools: `bench/paired.py` runs A, B, A in one GPU lock, each engine start through `bench/managed.py`. `bench/hostgate.py`
checks the host before A1 and after A2 (foreign CPU and foreign GPU compute only; our own processes are excluded, and the
load average is recorded but not a gate, because our engine's pool threads keep it above 2). `bench/bench_server.py`
has the fast-protocol flags. The fast protocol is `runs=1 warmup=off decode-only` (or without `--decode-only` for prefill).

First measured use: `mtp1` (A, the patched build with `--mtp 1`) against `mtp0` (B, drafting off), node 0 only, decode only,
2026-11-20, one session. Raw data: [`bench/paired/2026-11-20-mtp1-vs-mtp0/`](bench/paired/2026-11-20-mtp1-vs-mtp0/).

| Run | Engine start to ready | Decode request | Decode tok/s |
| --- | ---: | ---: | ---: |
| A1 (mtp1) | 22.6 s | 8.8 s | 32.45 |
| B (mtp0) | 25.5 s | 9.9 s | 28.49 |
| A2 (mtp1) | 25.5 s | 8.7 s | 32.53 |

- Whole comparison: 113.8 s wall, including the three teardowns (2.8 s each) and both gates. Under the 3-minute target.
- Drift between the two baseline runs: 0.25%. Pair reliable; both gates valid (foreign CPU 0.1 cores, no foreign GPU
  compute).
- Variant difference against the mean of A1 and A2 (32.49 tok/s): **-12.3%**. This is outside the expected -15% to -25%
  (smaller drop), so turning MTP off costs less here than the expectation.
- Caveat on B: the engine log still says "MTP block loaded" for `mtp0`, and reports "drafts accepted 0 of 0" for it, so the
  drafter ran no drafts. The difference is drafting on against off, not the VRAM the block takes (1.27 GiB free in both).
- Not measured: prefill (this comparison is decode only), more than one pair, and other sessions. The 2 to 5% noise between
  sessions was not remeasured here.
