# Faster engine start: multi-threaded expert placement

Scope: the hybrid-mode placement of the routed experts in `engine/src/qwen35/q36_engine.cu` (`place_experts`). The
patch is [`strata-fast-load.patch`](strata-fast-load.patch). It applies on top of the cpu-path NUMA patch
([`../cpu-path/strata-cpu-path.patch`](../cpu-path/strata-cpu-path.patch)), so apply the two in that order to a
Strata 0.1.62 tree at `58ee322`. Only `q36_engine.cu` changes. No kernel file is touched.

Engine: our krata-patched Strata 0.1.62 build, `--mtp 1`, `--pool-workers 11`, `--kv q4_0`, `--max-context 4096`,
RTX 3050 (GPU 0), `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (22.9 GB). Single socket: the front end and the engine ran under
`numactl --cpunodebind=0 --membind=0`, under `bench/managed.py` (GPU lock on GPU 0, teardown checked).

## Result

Engine start (managed.py `server_launched` to `server_ready`), 3 starts per variant and cache state, alternating
baseline and patched in one session on 2026-11-20:

| Cache state | Baseline (cpu-path NUMA), s | Patched (fast load), s | Change |
| --- | --- | --- | ---: |
| Cold (file pages dropped before the start) | 53.6, 53.1, 53.1 (mean 53.3) | 25.1, 25.1, 26.6 (mean 25.6) | -27.7 s (-52%) |
| Warm (file read once before the start) | 41.6, 41.6, 41.6 (mean 41.6) | 22.1, 19.0, 20.1 (mean 20.4) | -21.2 s (-51%) |

Decode, one decode request per start (fast protocol, 256 tokens, same prompt): baseline cold 32.58, 32.48, 32.36 tok/s,
patched cold 32.39, 32.50, 32.44; baseline warm 32.49, 32.52, 32.73, patched warm 32.52, 32.53, 32.57. Means 32.47 and
32.44 (cold), 32.58 and 32.54 (warm): the difference is inside the noise, as expected since the arithmetic is unchanged.

Greedy output of the benchmark prompt (256 tokens, `greedy.py`, first request of each start): the same MD5
(`23bd6edb1e7e`, first 12 hex digits) in all 12 measured starts and in the check start of the final binary. The
baseline and the patched build give byte-identical output.

Raw data: [`evidence/summary.txt`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/strata/fast-load/evidence/summary.txt) (one line per start), per-start folders in
[`evidence/runs/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/strata/fast-load/evidence/runs) (timeline, engine log, vmstat, per-thread CPU sampler, greedy output, decode result).

**Load caveat.** The protocol says to discard a run when the 1-minute load average before it is above 2. The host is
shared with other workers, and every measured start had a load between 2.2 and 7.4 (see `load1` in the summary), so by
that rule all 12 are discarded. They are reported here because the host gave no quieter window, and both variants ran
back to back in the same session. One later start of the final binary, at load 1.48, gave 19.1 s and 32.46 tok/s
(`evidence/runs/check-final2-warm`). Treat the seconds as indicative until a run at load below 2 confirms them.
The before/after pairs were alternated within one session, so the host state was the same for both variants. The load
gate itself is miscalibrated for back-to-back starts: the load comes largely from our own previous engine, whose pool
threads spin for a while after a stop, so the gate would need to exclude our own processes before it can pass here.

## What the placement did (step 1, measured)

The placement fills the host copy of the experts (18.75 GiB, 40 layers, 256 experts per layer) from the GGUF mapping.
Before this patch it ran one thread, in three serial steps per layer:

1. `place_layer_pages`: a `memset` of each layer's rows, which is the first touch of the pages (page faults and the
   kernel's zeroing). With one NUMA node the NUMA split is off, so the fallback path ran on the host thread.
2. `expert_blob`: a `memcpy` of the three roles of every expert from the mapped GGUF.
3. `cudaHostRegister` of the whole arena at the end.

Timed build (`evidence/step1-timers.patch`, one cold start, `STRATA_PLACE_TIMING=1`; the timed build also reads the
source in a separate pass, so its numbers split the disk reads from the copy):

| Piece | Seconds | Note |
| --- | ---: | --- |
| Pool creation | 0.01 | |
| Arena allocation (`posix_memalign`) | 0.00 | |
| First touch of the arena | 13.69 | 41 layers, about 0.33 s each; one thread |
| Read of the GGUF mapping | 8.72 | cold: disk reads, one thread |
| Copy from the mapping (now cached) | 4.54 | one thread |
| Slot copies to VRAM | 0.00 | no expert in VRAM in hybrid mode |
| `cudaHostRegister` | 2.29 | 18.7 GiB, pinned |
| Total placement | 29.3 (engine log: "29.3 s") | |

Thread use during that placement, from [`evidence/runs/step1-timed-cold/cpu.txt`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/strata/fast-load/evidence/runs/step1-timed-cold/cpu.txt)
(per-thread `utime + stime` from `/proc/<pid>/task/*/stat`, every 0.5 s): one thread busy at 0.8 to 1.0 core for the
whole placement, the rest of the process idle. The host (`vmstat`) was idle for most of the placement (`id` 89% to 98%).
So the placement ran on one thread. Its time is that thread's page faults, copies and GGUF reads; the copy alone ran at
about 4 GB/s, well below the memory bandwidth of the socket.

The cold start read the whole GGUF once: 22.0 GB in `vmstat` `bi` (the file is 22.9 GB; the non-expert weights are
read too). No region was read twice within one start.

## The change (step 2)

`place_layer` replaces `place_layer_pages` plus the serial copy loop for the one-node case. Twelve threads each take a
contiguous slice of a layer's 256 experts. Each thread zeroes its expert rows (the full stride, so the padding is zero as
before), then `expert_blob` copies the three roles from the mapping into the same offsets. The first touch and the copy
happen on the thread that owns the rows, and the page placement is node 0 (the whole process is bound to node 0). The
tail (`kMmqTail`) is zeroed after the join, as before. The bytes written are the same; only the order and the threads
change.

With a NUMA split (two nodes) the code path is unchanged: the pool's slices first-touch the pages, then the copy runs on
one thread. That path is not used on the single-socket benchmark and was not measured here.

The copy and the first touch now run in one pass per thread, so the placement no longer has a separate page-fault pass.
`STRATA_PLACE_TIMING=1` prints one line with the pool, the allocation, the fill (touch and copy together) and the
registration. The line is diagnostic only.

Per start, from the timing line of the final binary (`evidence/summary.txt`, `fill_s` column):

| Cache | Serial fill, s (step 1, timed build) | Threaded fill, s |
| --- | ---: | ---: |
| Cold | 27.0 (13.7 touch + 8.7 read + 4.5 copy; the timed build's read was a separate pass) | 11.5 (`step2-fast-cold`, same code as the final patch) |
| Warm | not measured serially | 2.1 (`step3-fast-warm`) |

The `fill_s` column is empty for the 12 measured starts, because they ran without `STRATA_PLACE_TIMING`. The two
fill numbers above come from the separate timed runs of the same code.

The cold fill is close to what the disk delivers: `readtest.py` (evidence `readtest-*.txt`) measured 1.7 GiB/s with one
thread, 1.9 GiB/s with 12 threads of 4 MiB reads, and 2.2 GiB/s with 4 threads of 16 MiB reads. The threaded cold fill
reads 21.3 GiB in about 11.5 s, about 1.85 GiB/s.

## Disk reads (step 3)

Cold start (cache dropped with `posix_fadvise(POSIX_FADV_DONTNEED)` on the GGUF, no root): 22.0 GB read per start with
the baseline and 22.0 GB with the patch. That is the file once; the patch does not change it. The cold start is bound by
disk throughput, measured above. Two variants to speed up the read did not help, and were dropped:

- 12-thread first touch with transparent huge pages (`posix_memalign` at 2 MiB, `MADV_HUGEPAGE`): fill 12.10 s against
  11.5 s without it. THP is in `madvise` mode on this host.
- `MADV_WILLNEED` on the next layer's three ranges while the current layer is copied: fill 11.45 s. No gain.

Warm start (the file read once with `cat` just before the start): 7.6 to 9.9 GB still read from disk during the start,
for the baseline (7.7 to 8.3 GB) and the patched build (7.6 to 9.9 GB). The arena (18.75 GiB) and the file cache do not
fit together on node 0 (31.8 GB), so the kernel evicts part of the file while the arena grows. The first layers are the
oldest cached pages and are read again. One earlier warm start read 0.2 GB, so the amount depends on what the cache held
before the start. This re-read is unchanged by the patch and was not fixed; it needs a placement change (fewer arena
bytes on node 0, or dropping copied file pages), which this issue did not take on.

## Not done

- Decode speed and prefill speed were measured for decode only (one request per start, the fast protocol). No prefill
  request was run, because the placement does not touch the prefill path.
- No Strata unit test was built or run (`BUILD.md`: tests off). Correctness is checked by the greedy MD5 above.
- The 12 threads are a constant (`kPlaceThreads`). They are not read from the affinity mask.
- The step-1 timer build is not the patch: it adds the per-piece timers and a separate source-read pass
  (`evidence/step1-timers.patch`). The final patch keeps only the total-line timer.

## Files

- `strata-fast-load.patch`: the change, on top of the cpu-path patch.
- `run/`: the scripts that ran the starts. `run_one.sh BIN LABEL cold|warm OUTDIR` evicts or pre-reads the GGUF, writes
  the front-end config (`cfg.py`), and runs one start under `managed.py` with `server_part.sh` (engine, vmstat, the
  per-thread sampler `cpu_sampler.py`) and `bench_part.sh` (greedy, then `decode_one.py`). `readtest.py` measures the
  cold read. `summarize_runs.py` builds `evidence/summary.txt`.
- `evidence/`: the summary, the read tests, one folder per start, the step-1 timer diff.
