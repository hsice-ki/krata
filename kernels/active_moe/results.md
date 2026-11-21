# Results: Qwen3.6-35B-A3B on an RTX 3050 and an RTX 3060

Prefill and decode measurements for three things running the same model file on the same card (the RTX 3050
sections; the RTX 3060 has its own section and covers the kernel only):

- **Strata**, the whole model, started natively with `strata launch`.
- **llama.cpp**, the whole model, started with `llama serve`.
- **The fused kernel** from this folder ([writeup](writeup.md)). It computes the MoE block only, so its rows
  are the MoE part of a token, not a whole-model speed. Read them with that in mind.

Raw output for every number here is in [`bench/`](bench/).

Where a whole-model decode token spends its time (per-token split for llama.cpp and Strata, PCIe and CPU bandwidth,
routing skew, ranked next steps): [profile.md](profile.md) (issue #55, step 1).

## Progress

<!-- progress:start -->
### Whole model, RTX 3050, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`

The goal: make this number as high as possible. Each row is one benchmark; the bracket is the change against
the previous row of the same engine and setup. Rows with different run counts or Strata builds are not
directly comparable; see the note on each.

| Date | Change | Commit | Engine and setup | Decode tok/s | Prefill tok/s | Note |
| --- | --- | --- | --- | ---: | ---: | --- |
| 2026-11-19 | First benchmark (3 runs, decode only) | b7a7dcf | Strata 0.1.59 (installed) | 24.52 |  | 3 runs, no prefill measured yet |
| 2026-11-19 | First benchmark (3 runs, decode only) | b7a7dcf | llama.cpp b12375, --n-cpu-moe 30 | 24.71 |  | most offload that fits 8 GB |
| 2026-11-20 | Added prefill, rerun (3 runs) | 6d5d254 | Strata 0.1.59 (installed) | 25.87 (+5.5%) | 149.3 | drift vs the first run is about 5% |
| 2026-11-20 | Added prefill, rerun (3 runs) | 6d5d254 | llama.cpp b12375, --n-cpu-moe 30 | 25.37 (+2.7%) | 164.1 |  |
| 2026-11-20 | PR #49: unmodified source build (7 runs) | 3cbeeb1 | Strata 0.1.62 source build | 26.65 | 148.8 | different Strata version from the installed rows |
| 2026-11-20 | PR #51: fused step on 1 layer (7 runs) | 0302090 | Strata 0.1.62 + fused step, N=1 | 24.8 | 143.2 | unmodified build in the same session: 24.93 tok/s; no measurable gain |
| 2026-11-20 | MTP off, 7 runs, same session as MTP rows (session 1) | 80510e1 | Strata 0.1.62 source build, MTP off (#60) | 24.21 |  | bench prompt; prompts code/prose/list: 24.16/24.17/24.34; 4k context; MTP block loaded anyway (1.27 GiB VRAM free), no drafts |
| 2026-11-20 | MTP on, --mtp 4 (GGUF draft block), 7 runs, bench prompt; acceptance 39% | 80510e1 | Strata 0.1.62 source build, MTP --mtp 4 (#60) | 24.13 |  | code 33.16, prose 21.55, list 25.61 tok/s; acceptance code 68%, prose 31%, list 42%; 4k context, same VRAM as off |
| 2026-11-20 | MTP on, --mtp 2 (GGUF draft block), 7 runs, bench prompt; acceptance 55% | 80510e1 | Strata 0.1.62 source build, MTP --mtp 2 (#60) | 28.49 |  | code 34.79, prose 28.90, list 31.54 tok/s; acceptance code 80%, prose 54%, list 65%; 4k context, same VRAM as off |
| 2026-11-20 | MTP off, 7 runs, repeat in a later session (session 2) | 80510e1 | Strata 0.1.62 source build, MTP off (#60) | 24.64 (+1.8%) |  | code 24.41, prose 24.63, list 24.50 tok/s; host load 19 to 23 during the run |
| 2026-11-20 | MTP off, session 3 (follow-up) | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), off | 24.25 | 149.5 | bench prompt, 7 runs. code 24.19; prefill 2,393 to 2,397 prompt tokens, 7 runs; greedy text is the reference for the byte compares |
| 2026-11-20 | MTP --mtp 1, session 3 | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), depth 1 | 29.26 |  | bench prompt, 7 runs. code 31.35 tok/s; acceptance bench 71.8%, code 86.9%; greedy text identical to off on 4 prompts |
| 2026-11-20 | MTP --mtp 2, session 3 | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), depth 2 | 27.44 | 145 | bench prompt, 7 runs. code 33.62 tok/s; acceptance bench 55.4%, code 80.1%; prefill 145.0 is 3% under off; greedy identical on 4 prompts |
| 2026-11-20 | MTP --mtp 3, session 3 | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), depth 3 | 26.39 |  | bench prompt, 7 runs. code 35.05 tok/s; acceptance bench 45.0%, code 74.7%; greedy identical on 4 prompts |
| 2026-11-20 | MTP --mtp 4, session 3 | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), depth 4 | 25.3 | 145.1 | bench prompt, 7 runs. code 35.8 tok/s; acceptance bench 39.2%, code 68.1%; prefill 145.1; greedy identical on 4 prompts |
| 2026-11-20 | MTP off, 1,024-token story, 7 runs | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), long 1024, off | 23.54 |  | story prompt (new long prompt, the bench prompt stops at 560 tokens); 1,024 tokens every run |
| 2026-11-20 | MTP --mtp 2, 1,024-token story, 7 runs | 4121f1f | Strata 0.1.62 source build, MTP follow-up (#60), long 1024, depth 2 | 27.14 |  | acceptance over the 7 runs 56.8%; 1,024 tokens every run; +15% against off in the same session |
| 2026-11-20 | cpu-path: unmodified build, session 1 (baseline) | 8ed0d24 | Strata 0.1.62 source build | 26.74 (+0.3%) | 148.5 (-0.2%) | 7 runs (26.35 to 27.01); host load 7.5 at start; greedy md5 ff3e53e2 (other starts 23bd6edb); strata/cpu-path/evidence/runs/bench-base1 |
| 2026-11-20 | cpu-path: phase timers on (STRATA_CPU_PHASE=1), old placement | 8ed0d24 | Strata 0.1.62 + cpu-path phase timers | 26.45 |  | 7 runs (26.31 to 26.52); measurement only; per-call split in cpu_path.md; greedy md5 3ccdf0e0 (outlier) |
| 2026-11-20 | cpu-path: NUMA first touch of the host experts, timers on | 8ed0d24 | Strata 0.1.62 + cpu-path NUMA placement | 37.87 |  | 7 runs (37.66 to 37.88); pool 0.62 to 0.33 ms per CPU layer; pages 50/50 on nodes 0 and 1; greedy md5 23bd6edb |
| 2026-11-20 | cpu-path: NUMA first touch of the host experts (session 2) | 8ed0d24 | Strata 0.1.62 + cpu-path NUMA placement | 38.38 (+1.3%) | 149 | 7 runs (38.17 to 38.43); unmodified build in the same queue: 24.20 (next row); greedy md5 23bd6edb |
| 2026-11-20 | cpu-path: unmodified build, session 2 (baseline for NUMA session 2) | 8ed0d24 | Strata 0.1.62 source build | 24.2 (-9.5%) | 149.4 (+0.6%) | **REGRESSION** 7 runs (24.09 to 24.21); host load 2.9 at start; greedy md5 23bd6edb |
| 2026-11-20 | cpu-path: unmodified build, session 3 (baseline for NUMA session 3) | 8ed0d24 | Strata 0.1.62 source build | 24.08 (-0.5%) | 149.5 (+0.1%) | 7 runs (23.99 to 24.12); greedy md5 23bd6edb in both greedy runs |
| 2026-11-20 | cpu-path: NUMA first touch (session 3) | 8ed0d24 | Strata 0.1.62 + cpu-path NUMA placement | 38.38 (+0.0%) | 149.1 (+0.1%) | 7 runs (38.26 to 38.41); baseline in the same session 24.08 (+59%); greedy md5 23bd6edb in both greedy runs |
| 2026-11-20 | cpu-path: unmodified build, session 4 (baseline for NUMA session 4) | 8ed0d24 | Strata 0.1.62 source build | 23.91 (-0.7%) | 149.5 (+0.0%) | 7 runs (23.74 to 23.91); greedy md5 23bd6edb in both greedy runs |
| 2026-11-20 | cpu-path: NUMA first touch (session 4) | 8ed0d24 | Strata 0.1.62 + cpu-path NUMA placement | 38.73 (+0.9%) | 147.3 (-1.2%) | 7 runs (38.59 to 38.74); baseline in the same session 23.91 (+62%); greedy md5 23bd6edb in both greedy runs |
| 2026-11-20 | cpu-path: pinned arena, first touch by pinned threads (attempt, no effect) | 8ed0d24 | Strata 0.1.62 + cpu-path NUMA placement | 26.44 (-31.7%) |  | **REGRESSION** 7 runs; pages stayed on node 1 (driver faults in cudaHostAlloc pages); reverted in 8ed0d24; greedy md5 85da18a9 |
| 2026-11-20 | cpu-path follow-up: unmodified build, session A | 12ef93f | Strata 0.1.62 source build | 24.26 (+1.5%) | 149.5 (+0.0%) | 7 runs (24.15 to 24.27); same session as the interleave rows; greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: numactl --interleave=all, unmodified build | 12ef93f | Strata 0.1.62 + numactl interleave (unmodified) | 35.46 | 149.4 | 7 runs (35.25 to 35.48); +46% vs the unmodified row of the same session; 89% of the patched speed; greedy md5 23bd6edb |
| 2026-11-20 | cpu-path follow-up: numactl --cpunodebind=0,1 --interleave=all, unmodified build | 12ef93f | Strata 0.1.62 + numactl interleave (unmodified) | 35.12 (-1.0%) | 149.5 (+0.1%) | 7 runs (35.10 to 35.13); same as interleave alone within 1%; greedy md5 23bd6edb |
| 2026-11-20 | cpu-path follow-up: patched build, session A (reference for interleave) | 12ef93f | Strata 0.1.62 + cpu-path NUMA placement | 39.9 (+50.9%) | 147.1 | 7 runs (39.88 to 39.92); greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: unmodified build, session A, last | 12ef93f | Strata 0.1.62 source build | 26.86 (+10.7%) | 148.6 (-0.6%) | 7 runs (26.80 to 27.31); drift within one session: 24.26 at the start, 26.86 at the end; greedy md5 eed530c0 (2 runs, outlier) |
| 2026-11-20 | cpu-path follow-up: patched build, MTP off, session B | 12ef93f | Strata 0.1.62 + cpu-path NUMA placement | 38.3 (-4.0%) | 149.1 (+1.4%) | **REGRESSION** 7 runs (37.95 to 38.32); reference for the MTP row; greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: unmodified build, MTP off, session B | 12ef93f | Strata 0.1.62 source build | 26.35 (-1.9%) | 148.4 (-0.1%) | 7 runs (26.12 to 26.38); same session as the patched MTP rows; greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: patched build + MTP 1 (drafting mtp) | 12ef93f | Strata 0.1.62 + cpu-path NUMA + MTP 1 | 44.48 | 145.5 | 7 runs (44.19 to 44.56); +16% vs patched MTP off in the same session; 107 of 149 drafts accepted in the sampled lines (72%); greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: pool sync timers on (STRATA_POOL_SYNC=1, STRATA_CPU_PHASE=1) | 12ef93f | Strata 0.1.62 + cpu-path phase timers | 38.02 (+43.7%) | 149.2 | 7 runs (37.76 to 38.09); measurement only; sync 0.001 ms per layer, work 0.31 ms; greedy md5 23bd6edb (2 runs) |
| 2026-11-20 | cpu-path follow-up: patched build, sync timers off, same session as the timers row | 12ef93f | Strata 0.1.62 + cpu-path NUMA placement | 38.7 (+1.0%) | 149.1 (+0.0%) | 7 runs (38.52 to 38.73); greedy md5 ce988993 (2 runs, a new start-up outlier) |
| 2026-11-20 | cpu-path follow-up: llama.cpp default | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 26.7 | 217.8 | 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | cpu-path follow-up: llama.cpp --numa distribute | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 26.21 (-1.8%) | 169.9 (-22.0%) | **REGRESSION** 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | cpu-path follow-up: llama.cpp numactl --interleave=all | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 26.54 (+1.3%) | 206.4 (+21.5%) | 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | cpu-path follow-up: llama.cpp -t 12 -tb 12 | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 27.44 (+3.4%) | 218.1 (+5.7%) | 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | cpu-path follow-up: llama.cpp -t 24 -tb 24 | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 26.64 (-2.9%) | 218.6 (+0.2%) | **REGRESSION** 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | cpu-path follow-up: llama.cpp -t 48 -tb 48 | 12ef93f | llama.cpp 9d25e0014 --n-cpu-moe 30 | 19.7 (-26.1%) | 217.6 (-0.5%) | **REGRESSION** 7 runs; same host state as the Strata follow-up rows (not interleaved in time with them); see cpu_path.md section 2 |
| 2026-11-20 | node 0 baseline, patched build, MTP 1, 11 workers, 7 runs | 9dcf5fe | Strata-node0-MTP1-11w-full | 32.22 | 145.8 | single socket (numactl node 0, STRATA_NUMA_POOL=0); 7 runs 32.18 to 32.23; greedy md5 23bd6edb (2 runs); out/bench-f-n0-base.json |
| 2026-11-20 | N=2 resident layers (STRATA_Q36_GPU_EXPERT_LAYERS=2, 0.91 GiB), same session | 9dcf5fe | Strata-node0-MTP1-11w-full | 34.33 (+6.5%) | 143.7 (-1.4%) | +6.4% vs the mean of the two base rows (32.31); prefill -1.4%; greedy changes (md5 30c703a3, both runs), coherent; 7 runs 34.26 to 34.34 |
| 2026-11-20 | node 0 baseline repeat, same session as N=2 | 9dcf5fe | Strata-node0-MTP1-11w-full | 32.41 (-5.6%) | 145.8 (+1.5%) | **REGRESSION** drift check: 0.6% above the first base row; 7 runs 32.37 to 32.43; greedy md5 23bd6edb |
| 2026-11-20 | screening, 3 runs: N=0 base | 9dcf5fe | Strata-node0-MTP1-11w-screening | 32.5 |  | screening, 3 runs (decode only, 1 warm-up); 32.44 to 32.50; node 0, 11 workers |
| 2026-11-20 | screening, 3 runs: N=1 resident (0.45 GiB) | 9dcf5fe | Strata-node0-MTP1-11w-screening | 33.48 (+3.0%) |  | screening, 3 runs; +3.0% vs N=0 screening row; 33.45 to 33.51; 2.0 ms per GiB |
| 2026-11-20 | screening, 3 runs: N=2 resident (0.91 GiB) | 9dcf5fe | Strata-node0-MTP1-11w-screening | 34.72 (+3.7%) |  | screening, 3 runs; +6.8% vs N=0 screening row; 34.68 to 34.75; N=3 does not fit (1988 MiB needed, 1640 free) |
| 2026-11-20 | prefill-profile: 256-token prompt (7 runs) | 3d1982e | Strata prefill 256 tok, cpu-path NUMA, node 0, ctx 4096 |  | 80 | 7 runs (78.8 to 80.3); prompts 254 to 259 tokens, 1 chunk, TTFT 3.22 s; one CPU socket (numactl node 0, 12 threads); GPU 0 lock; load 9.0 to 1.1 during the sweep; raw bench/profile/raw/prefill/final7-node0-4096 |
| 2026-11-20 | prefill-profile: 1,024-token prompt (7 runs) | 3d1982e | Strata prefill 1,024 tok, cpu-path NUMA, node 0, ctx 4096 |  | 158.8 | 7 runs (158.5 to 159.0); prompts 1,020 to 1,025 tokens, 2 chunks, TTFT 6.45 s; one CPU socket; same sweep as the 256 row |
| 2026-11-20 | prefill-profile: 2,397-token prompt (7 runs) | 3d1982e | Strata prefill 2,397 tok, cpu-path NUMA, node 0, ctx 4096 |  | 149.4 | 7 runs (149.1 to 149.6); prompts 2,395 to 2,399 tokens, 5 chunks, TTFT 16.05 s; PCIe copy busy 99.8% of the request; one CPU socket; same sweep as the 256 row; dual-socket run before the rule (5 runs, 146.9) is superseded |
| 2026-11-20 | prefill-profile: 2,397 tokens at 2,560 context (screening, 3 runs) | 3d1982e | Strata prefill 2,397 tok, cpu-path NUMA, node 0, ctx 2560 (screening) |  | 149.7 | screening, 3 runs (149.7 to 149.8); prompts 2,400 to 2,402 tokens; one CPU socket; shows the 4,096 context costs nothing; the --prefill 1024 variant at this context is refused by the engine (VRAM), so no row |
| 2026-11-20 | baseline (cpu-path NUMA), cold file cache | 28cadb5 | Strata 0.1.62 + cpu-path NUMA + fast load | 32.47 |  | engine start seconds, 3 starts: 53.6, 53.1, 53.1 s (mean 53.3); 1 decode request each; greedy output md5 23bd6edb1e7e; node 0; load 1-min 2.2 to 7.4 (above the 2 limit, see strata/fast-load/NOTES.md) |
| 2026-11-20 | fast load (12-thread fill), cold file cache | 28cadb5 | Strata 0.1.62 + cpu-path NUMA + fast load | 32.44 (-0.1%) |  | engine start seconds, 3 starts: 25.1, 25.1, 26.6 s (mean 25.6); 1 decode request each; greedy output md5 23bd6edb1e7e; node 0; load 1-min 4.9 to 6.0 (above the 2 limit, see strata/fast-load/NOTES.md) |
| 2026-11-20 | baseline (cpu-path NUMA), warm file cache | 28cadb5 | Strata 0.1.62 + cpu-path NUMA + fast load | 32.58 (+0.4%) |  | engine start seconds, 3 starts: 41.6, 41.6, 41.6 s (mean 41.6); 1 decode request each; greedy output md5 23bd6edb1e7e; node 0; load 1-min 6.0 to 7.1 (above the 2 limit, see strata/fast-load/NOTES.md) |
| 2026-11-20 | fast load (12-thread fill), warm file cache | 28cadb5 | Strata 0.1.62 + cpu-path NUMA + fast load | 32.54 (-0.1%) |  | engine start seconds, 3 starts: 22.1, 19.0, 20.1 s (mean 20.4); 1 decode request each; greedy output md5 23bd6edb1e7e; node 0; load 1-min 5.8 to 6.1 (above the 2 limit, see strata/fast-load/NOTES.md) |
| 2026-11-20 | paired A1 | 28cadb5 | mtp1 (node 0) | 32.45 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | 28cadb5 | mtp0 (node 0) | 28.49 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 | 28cadb5 | mtp1 (node 0) | 32.53 (+0.2%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | #82 paired, 5 resident layers, A1 | 690afa1 | current (node 0) | 32.54 | 145.6 | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, 5 resident layers, B | 690afa1 | freed-5res (node 0) | 37.73 | 155.4 | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 bdae485c |
| 2026-11-20 | #82 paired, 5 resident layers, A2 | 690afa1 | current (node 0) | 32.39 (-0.5%) | 145.9 (+0.2%) | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, slots, A1 | 690afa1 | current (node 0) | 32.22 (-0.5%) | 146 (+0.1%) | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, slots, B | 690afa1 | freed-auto-slots (node 0) | 49.33 | 144.5 | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 954157bf |
| 2026-11-20 | #82 paired, slots, A2 | 690afa1 | current (node 0) | 32.46 (+0.7%) | 145.8 (-0.1%) | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, placement pinned, A1 | 690afa1 | current (node 0) | 32.54 (+0.2%) | 145.8 (+0.0%) | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, placement pinned, B | 690afa1 | freed-0slots (node 0) | 33.24 | 145.7 | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | #82 paired, placement pinned, A2 | 690afa1 | current (node 0) | 32.51 (-0.1%) | 145.8 (+0.0%) | protocol: runs=1 warmup=off; paired A-B-A, reliable; greedy md5 23bd6edb |
| 2026-11-20 | paired A 2,397 prompt tokens (issue #84 baseline) | 58ee322+cpu-path+fast-load+layer-major | chunked 2397 prompt (node 0) |  | 145.25 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; A1 145.30, A2 145.20, drift 0.07% |
| 2026-11-20 | paired B 2,397 prompt tokens, STRATA_Q36_LAYER_MAJOR=1 (issue #84) | 58ee322+cpu-path+fast-load+layer-major | layer-major 2397 prompt (node 0) |  | 753.2 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; drift of A 0.07%; greedy md5 identical |
| 2026-11-20 | paired A 1,024 prompt tokens (issue #84 baseline) | 58ee322+cpu-path+fast-load+layer-major | chunked 1024 prompt (node 0) |  | 126.9 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; A1 127.10, A2 126.70, drift 0.31% |
| 2026-11-20 | paired B 1,024 prompt tokens, STRATA_Q36_LAYER_MAJOR=1 (issue #84) | 58ee322+cpu-path+fast-load+layer-major | layer-major 1024 prompt (node 0) |  | 357.3 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; drift of A 0.31% |
| 2026-11-20 | paired A 256 prompt tokens (issue #84 baseline) | 58ee322+cpu-path+fast-load+layer-major | chunked 256 prompt (node 0) |  | 112.05 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; A1 112.40, A2 111.70, drift 0.62% |
| 2026-11-20 | paired B 256 prompt tokens, STRATA_Q36_LAYER_MAJOR=1 (issue #84) | 58ee322+cpu-path+fast-load+layer-major | layer-major 256 prompt (node 0) |  | 111.5 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; one chunk, same work as A; -0.49% inside drift |
| 2026-11-20 | paired A decode 256 tokens (issue #84 check) | 58ee322+cpu-path+fast-load+layer-major | chunked decode 256 (node 0) | 32.36 |  | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; A1 32.38, A2 32.33, drift 0.15% |
| 2026-11-20 | paired B decode 256 tokens, STRATA_Q36_LAYER_MAJOR=1 (issue #84 check) | 58ee322+cpu-path+fast-load+layer-major | layer-major decode 256 (node 0) | 32.49 |  | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1, 4096 context; decode path unchanged, +0.42% inside drift |
| 2026-11-20 | paired A 3,750 prompt tokens, context 4096 (issue #84 near-limit check) | 58ee322+cpu-path+fast-load+layer-major | chunked 3750 prompt (node 0) |  | 142.8 | protocol: fast (1 run, no warm-up), paired A1-B-A2, single socket node 0, RTX 3050, --mtp 1; A1 142.80, A2 142.60, drift 0.14%; B ran the chunked path (layer-major buffers did not fit) |
| 2026-11-20 | paired B 3,750 prompt tokens: layer-major requested, FELL BACK to chunked (buffers did not fit, 28 MiB free) (issue #84) | 58ee322+cpu-path+fast-load+layer-major | layer-major 3750 prompt (node 0) |  | 142.6 | fallback, not a layer-major result: chunked vs chunked; drift of A 0.14% |
| 2026-11-20 | paired A1 (run 1 of 4) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.25 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v1.70 (node 0) | 38.96 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 1 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.13 (-0.4%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 2 of 4) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.21 (+0.2%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v2.10 (node 0) | 41.28 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 2 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.1 (-0.3%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots auto (node 0) | 43.21 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 3 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.11 (+0.0%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 3 of 4) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.13 (+0.1%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v2.42 (node 0) | 43.26 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 4 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.22 (+0.3%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v3.20 (node 0) | 44.68 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 5 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.18 (-0.1%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v2.80 (node 0) | 45.48 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 6 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.06 (-0.4%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 | gpu-weights+slots | slots ref (expert-vram 0) warm (node 0) | 33.25 |  | protocol: runs=1 warmup=on decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots auto warm (node 0) | 51.08 |  | protocol: runs=1 warmup=on decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 | gpu-weights+slots | slots ref (expert-vram 0) warm (node 0) | 32.96 (-0.9%) |  | protocol: runs=1 warmup=on decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 4 of 4) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.24 (+0.5%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | gpu-weights+slots | slots v2.90 (node 0) | 45.42 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 7 of 7) | gpu-weights+slots | slots ref (expert-vram 0) (node 0) | 33.28 (+0.1%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 1 of 6) | 58ee322+combined | alloff (node 0) | 32.35 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired B | 58ee322+combined | freepacked-auto (node 0) | 49.23 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 1 of 6) | 58ee322+combined | alloff (node 0) | 32.44 (+0.3%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 2 of 6) | 58ee322+combined | alloff (node 0) |  | 145.4 | protocol: runs=1 warmup=off prefill-only prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B | 58ee322+combined | layer-major (node 0) |  | 757.1 | protocol: runs=1 warmup=off prefill-only prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 2 of 6) | 58ee322+combined | alloff (node 0) |  | 145.2 (-0.1%) | protocol: runs=1 warmup=off prefill-only prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 3 of 6) | 58ee322+combined | alloff (node 0) | 32.51 | 145.2 (+0.0%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B (run 1 of 4) | 58ee322+combined | combined-max-slots (node 0) | 50.24 | 720.6 | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 3 of 6) | 58ee322+combined | alloff (node 0) | 32.46 (-0.2%) | 145.4 (+0.1%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 4 of 6) | 58ee322+combined | alloff (node 0) | 32.38 (-0.2%) | 145.2 (-0.1%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B (run 2 of 4) | 58ee322+combined | combined-max-slots (node 0) | 50.35 (+0.2%) | 718.7 (-0.3%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 4 of 6) | 58ee322+combined | alloff (node 0) | 32.27 (-0.3%) | 145.2 (+0.0%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A1 (run 5 of 6) | 58ee322+combined | alloff (node 0) | 32.42 (+0.5%) | 145.3 (+0.1%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, UNRELIABLE |
| 2026-11-20 | paired B (run 3 of 4) | 58ee322+combined | combined-max-slots (node 0) | 50.05 (-0.6%) | 718.3 (-0.1%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, UNRELIABLE |
| 2026-11-20 | paired A2 (run 5 of 6) | 58ee322+combined | alloff (node 0) | 33.68 (+3.9%) | 145.3 (+0.0%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, UNRELIABLE |
| 2026-11-20 | paired A1 (run 6 of 6) | 58ee322+combined | alloff (node 0) | 32.5 (-3.5%) | 145.5 (+0.1%) | **REGRESSION** protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B (run 4 of 4) | 58ee322+combined | combined-max-slots (node 0) | 50.35 (+0.6%) | 720.4 (+0.3%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A2 (run 6 of 6) | 58ee322+combined | alloff (node 0) | 32.51 (+0.0%) | 145.2 (-0.2%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A1 | 58ee322+combined | alloff-mtp0 (node 0) | 28.33 | 148.9 | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B | 58ee322+combined | combined-max-slots-mtp0 (node 0) | 43 | 824.6 | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired A2 | 58ee322+combined | alloff-mtp0 (node 0) | 28.23 (-0.4%) | 148.9 (+0.0%) | protocol: runs=1 warmup=off prefill-tokens=2397; paired A-B-A, reliable |
| 2026-11-20 | paired B: STRATA_Q36_FREE_PACKED=1 --expert-vram 0, combined build (issue #95) | 58ee322+combined | freepacked0 (node 0) | 33.12 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A vs all-off, reliable, drift 0.15%; greedy md5 23bd6edb same as all-off |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 0 slots per layer (0.00 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 33.25 | 757.7 | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 33.24), prefill 2865 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 4 slots per layer (0.29 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 38.33 (+15.3%) | 752.9 (-0.6%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 38.0), prefill 2864 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 8 slots per layer (0.59 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 41.91 (+9.3%) | 751.1 (-0.2%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 39.22), prefill 2864 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 12 slots per layer (0.88 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 45.93 (+9.6%) | 751.4 (+0.0%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 40.62), prefill 2867 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 16 slots per layer (1.17 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 48.21 (+5.0%) | 749.1 (-0.3%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 42.08), prefill 2864 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 18 slots per layer (1.32 (auto) GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 49.34 (+2.3%) | 747 (-0.3%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 43.3), prefill 2862 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 20 slots per layer (1.46 GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 50.22 (+1.8%) | 747.2 (+0.0%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 43.39), prefill 2864 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | FREE_PACKED + LAYER_MAJOR, 21 slots per layer (1.54 (engine maximum) GiB), --mtp 1 (issue #94/#95) | 58ee322+combined | slots+layer-major (node 0) | 51.82 (+3.2%) | 746.7 (-0.1%) | single session sweep (bench/../strata/combined/run/sweep.py), not paired: decode is the second request (cold first request 45.04), prefill 2865 tokens on the layer-major path=True; layer-major took the 3,95x token prompt too |
| 2026-11-20 | cap 128 + round robin, 25 slots, bench_greedy protocol (issue #99) | 58ee322+combined+slot-tuning | slot-tuning bench decode warm (node 0) | 51.4 |  | paired A-B-A with bench_greedy.py, 21 slots stock policy as A (50.2 to 50.4): B 50.72 (+0.8%) and 52.13 (+4.5%) reliable; first pair unreliable (A drift 3.4%). The warm same-prompt bench has little left to gain |
| 2026-11-20 | cap 128 + round robin, 21 slots, bench_server cold request (issue #99) | 58ee322+combined+slot-tuning | slot-tuning bench decode cold (node 0) | 45.99 |  | paired A-B-A, 1 run no warm-up: A 45.08/44.95, B 45.99 (+2.17%), reliable (drift 0.29%) |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 fast p3 prefetch off (node 0) | 46.22 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 fast p3 prefetch on (node 0) | 49.96 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 fast p3 prefetch off (node 0) | 46.54 (+0.7%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 fast p4 prefetch off (node 0) | 46.57 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 fast p4 prefetch on (node 0) | 49.85 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 fast p4 prefetch off (node 0) | 46.22 (-0.8%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 fast p10 prefetch off (node 0) | 46.31 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 fast p10 prefetch on (node 0) | 49.88 |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 fast p10 prefetch off (node 0) | 46.36 (+0.1%) |  | protocol: runs=1 warmup=off decode-only; paired A-B-A, reliable |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 chat p21 prefetch off (node 0) | 45.51 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 chat p21 prefetch on (node 0) | 49.03 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 chat p21 prefetch off (node 0) | 45.53 (+0.0%) |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 chat p22 prefetch off (node 0) | 46.49 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 chat p22 prefetch on (node 0) | 49.14 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 chat p22 prefetch off (node 0) | 47.03 (+1.2%) |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired A1 | ce0d6ba | slots25 node 0 chat p23 prefetch off (node 0) | 45.46 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired B | ce0d6ba | slots25 node 0 chat p23 prefetch on (node 0) | 49.49 |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |
| 2026-11-21 | paired A2 | ce0d6ba | slots25 node 0 chat p23 prefetch off (node 0) | 45.32 (-0.3%) |  | protocol: chat_probe 6 turns x 2 rounds, round 1 aggregate over the 300-token replies; STRATA_PRESERVE_THINKING=1; paired A-B-A, reliable |

### MoE block only (the fused kernel, 40 layers, router included)

Not a whole-model speed: attention and the output head are not included.

| Date | Change | Commit | Series | Decode ms/token | Decode tok/s | Prefill tok/s | Kernel alone ms | % of bandwidth peak | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-11-19 | First GGUF kernel (dp4a-free scalar decode) | e83cccb | kernel-moe | 13.775 | 72.6 |  | 9.437 | 35.4 | 3 runs |
| 2026-11-20 | Prefill and kernel-only timing added | 6d5d254 | kernel-moe | 13.67 | 73.2 (+0.8%) | 73.3 | 9.437 | 35.4 | 3 runs; prefill runs one token per call |
| 2026-11-20 | PR #33: one kernel for bf16 and GGUF | 6be7004 | kernel-moe | 13.65 | 73.3 (+0.1%) |  | 9.07 | 36.8 | same speed; 7-run kernel-alone figure from PR #36 |
| 2026-11-20 | PR #37: int8 activations, dp4a, no host syncs | 3cbeeb1 | kernel-moe | 10.335 | 96.75 (+32.0%) | 96.83 | 5.629 | 59.3 | 7 runs; max rel err 1.2e-4 |
| 2026-11-20 | PR #50: router inside the kernel | 0d055ac | kernel-moe | 6.34 | 157.7 (+63.0%) |  | 5.72 | 58.3 | 7 runs; % computed from 747 MB per token / 5.72 ms |
| 2026-11-20 | Per-token kernel, prefill, same session as the batched rows (baseline for #8) | 1244260 | kernel-moe |  |  | 157.2 |  |  | router in the kernel, one call per token, 2,397 tokens, 40 layers, 7 runs; 15,247 ms per pass |
| 2026-11-20 | Batched prefill (#8), first version: synchronous loads | a03870e | kernel-moe |  |  | 752.7 (+378.8%) |  |  | counting sort + INT8 mma, 2,397 tokens, 40 layers, 7 runs (751.9 to 753.8); 3,184 ms per pass |
| 2026-11-20 | Batched prefill (#8): cp.async staging, paired 32-value epilogue | 1244260 | kernel-moe |  |  | 1411.4 (+87.5%) |  |  | 2,397 tokens, 40 layers, 7 runs (1,408 to 1,413); 1,698 ms per pass; 9.0x the per-token kernel; 7.7% of INT8 tensor peak, 17.2% of bandwidth peak for the weights; not merged |
| 2026-11-20 | #57 fixed-ratio second term, float2 scales, aligned smem loads | 4fdbfb2 | kernel-moe |  |  | 1570.9 (+11.3%) |  |  | batched MoE only, 2,397 tokens, 40 layers, 7 runs; 1,526 ms per pass; fixed-ratio alone measured 1,580.6 tok/s before the aligned loads (no gain from them) |
| 2026-11-20 | #57 unroll group loops by 2 | 839bced | kernel-moe |  |  | 1601 (+1.9%) |  |  | 1,497 ms per pass, 7 runs; measured before the smem change below; double buffering skipped: no-load timing build 1,594 vs 1,683 ms, so loads cost at most 5% |
| 2026-11-20 | #57 weight smem sized per launch (3 blocks per SM), shared expert own launch | 839bced | kernel-moe |  |  | 1792.8 (+12.0%) |  |  | 1,337 ms per pass, 7 runs; 1 block per SM measured 2,296 ms vs 1,504 ms at 2, so occupancy is the lever |
| 2026-11-20 | #57 skip empty n-tiles of partial tiles | f64a843 | kernel-moe |  |  | 1952.2 (+8.9%) |  |  | 1,228 ms per pass, 7 runs; tiles are 84% full on average (31,945 tiles for 21,573 pairs x 40 layers / 32) |
| 2026-11-20 | #57 activations staged in 128-value halves | eecb483 | kernel-moe |  |  | 2079.4 (+6.5%) |  |  | 1,153 ms per pass, 7 runs; smem 20.6 KB for Q4_K gate/up |
| 2026-11-20 | #57 64-token tiles (reverted) | eecb483 | kernel-moe |  |  | 1836.1 (-11.7%) |  |  | **REGRESSION** 1,305 ms per pass, 7 runs: slower than 32-token tiles (1,153 ms); 168 registers, fewer blocks per SM, gate/up accumulators double; reverted. launch_bounds(128,4) before it: 1,155 ms, no change |
| 2026-11-20 | #57 final full run (real states, both paths) | 01d40ba | kernel-moe |  |  | 2061.5 (+12.3%) |  |  | 1,163 ms per pass, 7 runs (2,058 to 2,066); per-token same session 157.0 tok/s; 11.3% of INT8 peak, 25.2% of bandwidth peak for weights; err vs gguf 3.2e-4, vs per-token 6.5e-5; routes 12,080/12,080 |
<!-- progress:end -->

## Whole-model prefill profile (#63)

Prefill of the patched Strata build on the 3050 (node 0 only): 80.0 tok/s at 256 tokens, 158.8 at 1,024, 149.4 at 2,397. Each 512-token chunk streams all routed experts over PCIe (19.6 GB at 6.14 GB/s), so prefill time is ceil(n / 512) x 3.2 s. 8,000 tokens does not start on this card (context refused, VRAM). Details, split and ranked candidates: [`prefill_profile.md`](prefill_profile.md).

## Setup

| | |
| --- | --- |
| GPU | RTX 3050, 8 GB GDDR6, sm_86. About 240 MB is held by the desktop. |
| Host | 2 × Xeon E5-2650 v4 (48 threads), 60 GB RAM, NVIDIA driver 580.196.07 |
| Model | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (Unsloth, 22.9 GB). Routed experts: gate and up Q4_K, down Q5_K or Q6_K. Shared expert Q8_0. |
| Strata | 0.2.13.1, engine 0.1.59. Preset `q36-3050`: `--gpu 0 --context 4k --kv q4_0 --drafting off --mtp off --vision off --parallel 1` |
| llama.cpp | build 12375 (`9d25e0014`): `-ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1` |
| Kernel | `active_moe.cu` and `moe_common.cuh`, built with CUDA 12.8 for sm_86 |

Protocol: one warm-up pass, then the median of the runs, with the min and max over the runs. The kernel rows
(3050) are 7 runs, measured for this table with `test_qwen36_gguf.py` and `bench/real_states_bench.py`. The Strata
and llama.cpp rows are still the 3 runs of the earlier session: their min and max are over those 3 runs, and
they were not rerun, because workers do not start the servers. Greedy sampling, thinking off, speculative decoding
off.

- **Decode:** 256 output tokens after a short prompt. Speed is measured from the first to the last token.
- **Prefill:** a prompt of 2,397 tokens (2,396 for llama.cpp, from its own tokenizer count) and 1 output token.
  Speed is prompt tokens divided by the time to the first token. Each server run starts with a unique line,
  so no run can reuse a cached prefix.

## Peak bandwidth of the card

| | GB/s | % of peak |
| --- | ---: | ---: |
| Theoretical peak: 7001 MHz memory clock × 2 transfers × 128-bit bus | 224.0 | 100 |
| Measured: device-to-device copy of 512 MB (read plus write) | 207.5 | 92.6 |

[`bench/bw_peak.py`](bench/bw_peak.py) reads the clock and bus width from the CUDA runtime and runs the copy test.
The copy result is the practical ceiling for a kernel that only streams memory.

## Decode

| | Decode | Min to max over runs | Weight bytes per token | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strata, whole model | **25.9 tok/s** | 25.7 to 25.9 (3 runs) | 2.81 GB | 72.7 GB/s | not applicable, see below |
| llama.cpp, whole model | **25.4 tok/s** | 25.3 to 25.4 (3 runs) | 2.81 GB | 71.3 GB/s | not applicable, see below |
| Kernel, MoE block only, router included | 96.8 tok/s (10.34 ms) | 96.5 to 96.8 (7 runs) | 0.83 GB | 80.5 GB/s | **35.9%** |
| Kernel, MoE block only, kernel alone | 177.7 tok/s (5.63 ms) | 176.9 to 177.7 (7 runs) | 0.75 GB | 132.8 GB/s | **59.3%** |

- **Strata and llama.cpp are level.** The 0.5 tok/s gap is about 2%. An earlier run of the same settings gave
  24.5 and 24.7 tok/s, so run-to-run variation is the same size and the order flipped.
- **Weight bytes per token** come from the GGUF tensor sizes ([`bench/active_bytes.py`](bench/active_bytes.py)):
  0.63 GB for the 8 routed experts of all 40 layers and 2.18 GB for everything else read per token (shared experts,
  attention and linear-attention layers, norms, router and output head).
- **No percentage for the engines:** the model does not fit in 8 GB, so each engine reads part of the weights from
  GPU memory and part from system RAM through the CPU. Their bandwidth is the sum over two memory systems,
  and a percentage of the 3050's peak would not mean anything.
- **Kernel bytes** are the 8 routed experts plus the whole shared expert for each of the 40 layers. The router rows
  also count the fp32 router weights (2 MB per layer), because the torch router reads them on every token.
- **The kernel reaches 59% of peak on its own,** up from 37% before the int8 and phase C changes (same harness,
  see [Kernel steps](#kernel-steps)). Quantized rows now take int8 activations and reduce with `__dp4a`, and each unit
  loads 16 bytes of weights. The rest of the gap is latency in the two phases, not the unpacking. On bf16 weights the
  same structure reached 61 to 77% in the earlier runs (below).
- **Router-included decode is set by host launches, not by the kernel.** Computing the routes beforehand cuts the
  token from 10.3 ms to 5.6 ms. The torch router (matrix-vector product, softmax, top-8) runs as separate small
  launches between kernel calls, and on the real-states run it takes about 0.2 ms of host time per layer, more than
  the kernel's 0.14 ms. Decode is wall-clock, so it moves with host load: the same code gave 10.3 ms here and 13.5 ms in
  the real-states run. Compare kernel-alone rows, not decode, across those two runs.

## Router in the kernel (#6) and the CUDA graph (#7)

The router now runs inside the kernel. Phase 0 computes the 256 router logits and the shared-expert gate from the fp32
router weights, one warp per row. A grid barrier follows, and then every block computes the softmax, the top-8, the
renormalization and the shared-expert sigmoid from those logits, so no second barrier is needed. Phases A and C read
the routes from shared memory. The op keeps the path that takes precomputed ids and weights (`forward`, used by the
tests and the bf16 real-weights check). The router path is `forward_router`: it returns the output and the routes it
used.

**Tie rule.** Experts are ordered by probability, highest first. On equal probabilities the lower expert index comes
first. `torch.topk` does not document its order on ties, so `test_router_ties_go_to_lower_index` checks the kernel
against a stable sort. No exact ties occur on the test tokens, and there the kernel's ids equal `torch.topk`'s order
exactly.

**Decode, RTX 3050, Qwen3.6-35B-A3B-UD-Q4_K_XL, 256 tokens per layer, 40 layers, 7 runs, same harness as above**
(`test_qwen36_gguf.py`, `PEAK_GB_S=224`; raw: [`bench/kernel_q4_router.json`](bench/kernel_q4_router.json), log:
[`bench/test_qwen36_gguf_3050_router.log`](bench/test_qwen36_gguf_3050_router.log)). Bandwidth counts the kernel bytes
plus the router weights for the rows that run the router.

| Path | Decode | Min to max over runs | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: | ---: |
| Kernel, router in the kernel, wall clock | 157.7 tok/s (6.341 ms) | 6.340 to 6.357 ms | 131.1 GB/s | **58.5%** |
| Kernel, router in the kernel, one CUDA graph per layer | 158.5 tok/s (6.311 ms) | 6.310 to 6.335 ms | 131.8 GB/s | **58.8%** |
| Kernel, torch router on the host (the path before #6), wall clock | 99.5 tok/s (10.055 ms) | 10.047 to 10.069 ms | 82.7 GB/s | **36.9%** |
| Kernel alone, routes computed beforehand, CUDA events | 174.7 tok/s (5.724 ms) | 5.724 to 5.746 ms | 130.6 GB/s | **58.3%** |
| Prefill, 2,397 tokens, router in the kernel, wall clock | 157.4 tok/s (6.353 ms) | 6.342 to 6.355 ms | 130.9 GB/s | **58.4%** |

**Same, on the captured real hidden states** (302-token prompt, first 256 tokens per layer, 7 runs; raw:
[`bench/real_states_router.json`](bench/real_states_router.json), log:
[`bench/real_states_router_3050.log`](bench/real_states_router_3050.log)):

| Path | Decode | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: |
| Router in the kernel | 158.3 tok/s (6.317 ms) | 131.6 GB/s | **58.8%** |
| Torch router on the host | 96.2 tok/s (10.398 ms) | 80.0 GB/s | **35.7%** |
| Kernel alone | 175.4 tok/s (5.701 ms) | 131.1 GB/s | **58.5%** |

- **The router costs 0.62 ms per token now** (router in the kernel minus kernel alone, 10% of the time). On the host it
  cost 4.33 ms per token in the same session (10.055 minus 5.724 ms). The extra work is one barrier and the 2 MB of
  fp32 router weights read per layer.
- **The CUDA graph saves 0.03 ms per token** (0.5%). Its min to max range (6.310 to 6.335 ms) sits just below the
  eager range (6.340 to 6.357 ms), so the gain is small but consistent in these runs. Once #7 removed the host syncs, the
  per-call overhead was already small. The graph replay matches eager calls exactly on all 40 layers (largest
  difference 0.0, `graph_vs_eager_max_abs` in the JSON).
- **The ids match torch on every test token.** On the 256 decode tokens of each layer (10,240 token-layer pairs), the
  kernel's ids equal `torch.route`'s ids in order, with 0 differences. On the 8 correctness tokens of each correctness layer
  (layers 0, 20, 34, 38 and 39: 40 pairs), all ids match, and the max relative error of the router path is 9.99e-5
  against the `gguf` dequantizer.
- **Real states:** routing against llama.cpp stays at 12,080 of 12,080 token-layer pairs for the torch router, and the
  kernel's router picks the same set on 12,080 of 12,080 and the same order as `torch.route` on 12,080 of 12,080.
- **Not measured:** the RTX 3060 (the change was run on the 3050 only), and the bf16 real-weights check, which keeps the
  ids path because its router weights are bf16. The router path needs fp32 router weights.

## Kernel steps

The three quantized-kernel changes, measured on the RTX 3050 with the same GGUF file. Two comparisons:

**Before and after, same harness (7 runs each, `test_qwen36_gguf.py`, `PEAK_GB_S=224`).** The before row is
`origin/main` run in this session; the after row is this change. Raw: [`bench/kernel_q4_main_before.json`](bench/kernel_q4_main_before.json),
[`bench/kernel_q4.json`](bench/kernel_q4.json), logs next to them.

| Kernel | Decode, router included | Kernel alone | % of peak | Max rel err |
| --- | ---: | ---: | ---: | ---: |
| `origin/main` | 74.8 tok/s (13.38 ms) | 110.4 tok/s (9.06 ms) | 36.8% | 8.3e-07 |
| This change (#7, #5, #9) | 96.8 tok/s (10.34 ms) | 177.7 tok/s (5.63 ms) | 59.3% | 1.19e-04 |

**Per layer, kernel alone, one session** (a local timing script, not in the repo: 256 calls per pass, median of 5
with CUDA events; a timing build without phase C gives the phase A share):

| Kernel version | Layer 0 | Layer 39 |
| --- | ---: | ---: |
| After #5 (int8 activations), before the phase C change | 152.2 µs | 154.0 µs |
| Same build, phase C skipped (phase A and the grid sync only) | 87.2 µs | 87.1 µs |
| After #9 (this change) | 139.0 µs | 151.1 µs |

- **#7, host syncs.** The forward path had two `.item()` calls (the id range check) and queried occupancy and the
  smem attribute on every call. Ids are now checked on the device: an out-of-range id sets a flag that
  `moe_error(clear)` reads in tests, and the kernel uses expert 0 so it stays in bounds. The grid size is cached per
  (device, smem). Separate session, 3 runs: kernel alone 9.73 ms → 6.93 ms, decode 17.26 ms → 10.28 ms.
- **#5, int8 dot products.** Each 32-value block of the activations is stored as two int8 terms,
  `q1 * d1 + q2 * d2`, where `q2` is the rounding residual of `q1`. Weights are unpacked as 16-byte groups
  (16 low-nibble and 16 high-nibble weights per unit) and multiplied with `__dp4a`. The bf16 path is unchanged.
  Max relative error: one int8 term gave 1.0e-2 to 2.9e-2 on layers 0, 20, 34, 38 and 39 (rounding of the activations
  alone, which the emulation reproduces), above the 1e-2 limit, so the second term is needed. Two terms give
  8e-5 to 1.2e-4. Separate session, 3 runs: kernel alone 6.93 ms → 5.84 ms.
- **#9, phase C.** There was no Nsight Compute on the host (only `nsys`, which does not split a kernel), so the phase
  split comes from a timing build with phase C skipped. Before this change phase C was about 65 µs of the 152 µs
  layer (43%). Each row ran nine slots in sequence with 16 of 32 lanes busy, because a 512-value row has 16 units.
  Now a warp runs the slots in three steps of four, one 8-lane group per slot, and the four group sums are added at
  the end. Phase C fell by about 13 µs on layer 0 and about 3 µs on layer 39, and the rest of the time is latency in
  its loads. The activations for quantized rows come from global memory, so a quantized-only launch needs no fp32
  copy in shared memory and uses about half the shared memory.
- **Not done.** No batched prefill, and no CUDA graph in the benchmark loop (the issue asks for one). The per-call
  overhead that a graph would remove is already gone with #7.

## Prefill

| | Prefill | Min to max over runs | Prompt | Notes |
| --- | ---: | ---: | ---: | --- |
| Strata, whole model | **149 tok/s** | 149.2 to 149.4 (3 runs) | 2,397 tokens | batched prompt processing |
| llama.cpp, whole model | **164 tok/s** | 164.1 to 165.0 (3 runs) | 2,396 tokens | batched prompt processing |
| Kernel, MoE block only, router included | 96.8 tok/s (10.33 ms per token) | 96.8 to 96.9 (7 runs) | 2,397 tokens | one token per call, 35.9% of peak |
| Kernel, MoE block only, router included, batched (#8) | **1,411 tok/s** (1,698 ms per pass) | 1,408 to 1,413 (7 runs) | 2,397 tokens | INT8 tensor cores, 7.7% of the INT8 peak; see [Batched prefill](#batched-prefill-8) |

- llama.cpp prefills about 10% faster than Strata on this card.
- **The per-token kernel has no batched path.** It takes one token per call, so prefill reads every active expert again
  for each prompt token and runs at its decode speed. The engines process the prompt in batches: each expert's weights
  are read once and used for every token in the batch that was routed to it. That reuse is why their prefill is
  6× their decode, and why bandwidth is not the right measure for batched prefill.
- The batched kernel (#8) is the batch path. It is a new op in `prefill_mma.cu`; decode still uses the per-token kernel.

## Batched prefill (#8)

The batched path groups the prompt's (token, slot) pairs by expert with a stable counting sort, then runs an INT8
tensor-core GEMM per expert (`mma.sync.m16n8k16.s8`, two int8 activation terms as in the per-token kernel). The
shared expert runs in the same launch as expert 256. Weights stay in their GGUF formats: Q4_K, Q5_K, Q6_K, Q8_0.
Other formats fall back to the per-token kernel. Raw results: [`bench/prefill_mma_final.json`](bench/prefill_mma_final.json),
log: [`bench/prefill_mma_final.log`](bench/prefill_mma_final.log).

**Prefill, RTX 3050, Qwen3.6-35B-A3B-UD-Q4_K_XL, 2,397 tokens, 40 layers, MoE block only, router included.** One warm-up
pass, then 7 runs (`bench/prefill_mma_bench.py`, wall clock with a sync at the end, same protocol as the per-token row):

| Path | Pass (40 layers) | Tok/s | Min to max over runs | Notes |
| --- | ---: | ---: | ---: | --- |
| Per-token kernel, router in the kernel, same session | 15,247 ms | 157.2 | 157.2 to 157.2 | 6.36 ms per token |
| Batched, first version (synchronous loads) | 3,184 ms | 752.7 | 751.9 to 753.8 | [`bench/prefill_mma_v1_sync_staging.log`](bench/prefill_mma_v1_sync_staging.log), commit a03870e |
| Batched, final | 1,698 ms | **1,411** | 1,408 to 1,413 | 9.0× the per-token kernel; min and max are over whole passes |

Efficiency of the final batched path (per pass):

| Quantity | Value |
| --- | ---: |
| Useful operations (2 per multiply-add over 9 slots × 3 matrices × 40 layers) | 5.44 T, 3.20 TOPS |
| INT8 tensor operations executed (two int8 terms per activation value) | 10.9 T, 6.39 TOPS = **7.7%** of the 82.6 TOPS INT8 peak |
| Weight bytes staged by the tiles (each tile of 32 pairs streams its expert's rows) | 65.5 GB, 38.6 GB/s = **17.2%** of the 224 GB/s peak |
| Activation bytes (fp32 outputs written and read, quantized activations) | about 20 GB, so 22.6% of the peak with the weights |
| CUTLASS INT8 GEMM at the same shapes, one term (see below) | 24 to 36 TOPS |

Reading: the path is not limited by memory or by the tensor pipe. Each phase waits for its loads, and the unpack, the
scale epilogue and the sum over slots run as separate passes. Two blocks fit per SM (43 KB of shared memory), so
latency is hidden poorly. The next steps are a double-buffered weight and activation pipeline and a 64-token tile;
both need more shared memory per block, so they change the occupancy trade-off and are not done here.

**Ceiling (#46).** [`bench/cutlass_int8_gemm.cu`](bench/cutlass_int8_gemm.cu) with [`bench/cutlass_int8_gemm.txt`](bench/cutlass_int8_gemm.txt)
runs CUTLASS 3.x `GemmBatched` (int8 × int8 to int32, 128×128×64 tile, `mma` 16×8×32, 3 stages) on the same card.
At the MoE shapes (M = 75 or 150 tokens per expert, N = 512 or 2048, K = 2048 or 512) with 256 experts per launch it
reaches 19 to 36 TOPS with one int8 term per value. A single 8192³ GEMM reaches 38 TOPS, so the library is not at the
82.6 TOPS peak either. The batched kernel's useful rate is 3.2 TOPS, 9 to 17% of those figures. Its executed rate is
6.4 TOPS because it runs two int8 terms per value.

**Correctness.**
- Real hidden states (302 prompt tokens, all 40 layers, [`bench/capture`](bench/capture)): against the per-token
  kernel on the same routes, max rel err 4.5e-6. Against the `gguf` dequantizer on 8 tokens per layer, max rel err 3.7e-4.
- The expert set of every token-layer pair matches llama.cpp's choice: 12,080 of 12,080.
- Tests on real layers (`test_prefill_mma.py`): layers 0, 20, 34, 38 and 39 (Q4_K/Q5_K/Q6_K down projections, Q8_0
  shared expert), 64 tokens each: max rel err 5e-6 against the per-token kernel. One token and five tokens pass
  too. A bf16 bank takes the per-token fallback and matches the fp32 reference.

## Batched prefill tuning (#57)

Same benchmark as above (2,397 tokens, 40 layers, MoE block with router, 7 runs), one change per row, all in the
Progress log. Final full run: [`bench/prefill_tuning_final.json`](bench/prefill_tuning_final.json), log
[`bench/prefill_tuning_final.log`](bench/prefill_tuning_final.log).

| Step | Pass | Tok/s | Change |
| --- | ---: | ---: | --- |
| PR #56 | 1,698 ms | 1,411 | full run |
| Fixed-ratio second activation term, float2 scales, aligned loads | 1,526 ms | 1,571 | -10% time |
| Unroll group loops by 2 | 1,497 ms | 1,601 | -2% |
| Weight smem sized per launch (3 blocks per SM), shared expert own launch | 1,337 ms | 1,793 | -11% |
| Skip empty 8-token groups in partial tiles | 1,228 ms | 1,952 | -8% |
| Activations staged in 128-value halves | 1,153 ms | 2,079 | -6% |
| `launch_bounds(128, 4)` | 1,155 ms | 2,076 | none, dropped |
| 64-token tiles | 1,305 ms | 1,836 | slower, reverted |
| **Final, full run** | **1,163 ms** | **2,061** (2,058 to 2,066) | 1.46× PR #56, 13.1× the per-token kernel (157.0 tok/s) |

Final efficiency: 9.34 TOPS executed = **11.3%** of the 82.6 TOPS INT8 peak (4.67 TOPS useful); weights staged 56.4 GB/s =
25.2% of the 224 GB/s peak, 33.0% with the activations. The issue's 30% target is not reached.

- **Double buffering (step 1) not built.** The no-load timing build (no global reads, same compute) took 1,594 ms
  against 1,683 ms with loads, so the exposed load time was at most 5%.
- **Occupancy mattered most.** One block per SM took 2,296 ms against 1,504 ms for two. Shrinking shared memory (weight
  rows sized per format, activations in halves) brought three to four blocks per SM.
- **64-token tiles lose.** 168 registers and double the gate/up accumulators cut occupancy more than the weight reuse gains.
- **Load balance (step 4).** Tiles are 84% full on average. Skipping the empty 8-token groups gave 8%. Scheduling big
  experts first was not tried: the tile count (about 800 per layer) leaves little tail.
- **Unpack cost (step 3)** was not separated from the epilogue. Timing builds on the final kernel: fixed overhead
  (router, sort, quantize, output sum) 312 ms; no compute 575 ms; no load 1,067 ms; full 1,153 ms. So compute is about
  755 ms over the floor, loads add about 86 ms, and the fixed overhead is 27%.
- **What limits it now.** The mma work is a small part of the compute time. Per 32 values of K, each output element needs
  about five scalar operations (integer combine, convert, scale, min term) next to the mma, and the unpack of the
  weight words repeats per warp. Tensor use is therefore limited by that ALU work and by the 312 ms fixed part, not by
  loads. nsys on layer 0 (before the last three steps) gave gate/up 23.7 ms and down 14.3 ms per layer.
- **Correctness.** The fixed-ratio term changed the activation quantization from the per-token kernel's
  adaptive second scale to a fixed one (residual in units of xd/254). Against the gguf dequantizer on real states the
  max rel err is 3.2e-4 (3.7e-4 before), but against the per-token kernel it is now 6.5e-5 instead of 4.5e-6, because
  the two kernels no longer quantize identically. Routing is unchanged: 12,080 of 12,080 expert sets as llama.cpp.

Earlier steps of the same path, quick timing (batched only, 40 layers, 7 runs), for the record: cp.async staging,
2,315 ms per pass (1,035 tok/s); the paired 32-value epilogue on top, 1,683 ms per pass (1,424 tok/s). The final row
is the full bench run after both.

## Whole model with the fused step (#13)

The same whole-model protocol as the Strata rows above (`bench/bench_server.py`, 7 timed runs after a warm-up,
greedy, 256 output tokens, prefill of about 2,400 tokens), on the RTX 3050 under `flock /tmp/krata-gpu0.lock`, with
the preset `q36-3050` settings (4k context, drafting and MTP off, vision off, one slot). The three rows ran one after
another in one session. Build and run steps: [strata/BUILD.md](strata/BUILD.md). Patch: [strata/strata-active-moe.patch](strata/strata-active-moe.patch).
Raw: [strata/evidence/](strata/evidence/).

| Build | `STRATA_Q36_ACTIVE_MOE` | Layers eligible | Fused step ran | Decode | Min to max | Prefill |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Strata 0.1.62 source, unmodified | (no flag) | not applicable | not applicable | **26.65 tok/s** | 26.63 to 26.72 (7 runs) | 148.8 tok/s |
| Strata 0.1.62 source plus the gated patch | 0 | 0 of 40 | no | **26.62 tok/s** | 26.49 to 26.64 (7 runs) | 148.3 tok/s |
| Strata 0.1.62 source plus the gated patch | 1 | 0 of 40 | no | **27.66 tok/s** | 27.51 to 28.79 (7 runs) | 148.5 tok/s |

- **No row has the kernel running.** On this card every routed expert is in host memory (`0 of 256 per layer in VRAM`),
  so no layer has all experts resident and the gate never opens. The "kernel enabled" row the issue asks for does not
  exist yet. See [strata_integration.md](strata_integration.md#7-prototype-measured).
- The flag-on and flag-off rows run the same code path. Their 1 tok/s gap is host drift, not the kernel: the two
  ranges do not overlap, and the unmodified build sits with the flag-off run.
- Greedy text for the benchmark prompt is byte-identical in all three rows (1,484 bytes, `cmp` equal).
- Not comparable with the installed-engine row in the Decode table (25.9 tok/s): that is Strata 0.1.59 from the
  installed package, and these rows are the 0.1.62 source build. The engine also ignores `--kv q4_0` for this family.

### Split mode: one layer's experts in VRAM (#11)

`STRATA_Q36_GPU_EXPERT_LAYERS=N` keeps the routed experts of the first N main layers in VRAM. Those layers have no CPU
share and can run the fused step. The rest stay hybrid with no slots. On the 3050 at 4k only N=1 fits. N=2 needs about 2.1 GB
with two prompt staging buffers and 1.3 GB is free. N=1 runs with one staging buffer instead of two, which lowers
prompt speed in split mode only. Same protocol as above (7 runs, flock). Two sessions, run a few hours apart, because the host's other load moves
the hybrid decode a lot (see the spread). Within a session the rows are interleaved.

| Build | Setting | Session | Decode tok/s (median, min to max) | Prefill tok/s |
| --- | --- | --- | ---: | ---: |
| Unmodified | none | A | 26.65 (26.63 to 26.72) | 148.8 |
| Unmodified | none | B | 24.93 (24.64 to 24.94) | not run |
| Patched | N=0 | A | 24.20 (24.12 to 24.30) | 149.1 |
| Patched | N=1, fused step off | A | 27.57 (26.57 to 27.76) | 143.1 |
| Patched | N=1, fused step on | A | 24.68 (24.18 to 24.71) | 143.8 |
| Patched | N=1, fused step off | B | 24.52 (24.37 to 24.54) | 143.1 |
| Patched | N=1, fused step on | B | 24.80 (24.68 to 24.81) | 143.2 |

- **Kernel-enabled row:** the fused step ran on layer 0 (log: `fused decode MoE taken (layer 0)`). That is the #13 row.
- **Gain:** none measured. In session B, N=1 with the fused step is 24.80 against 24.52 without it, +1%, which is
  inside the spread. In session A the two settings differ by -10%, which is noise (session A's own unmodified row sits
  at 26.65 while session B's sits at 24.93). One layer of 40 is about 2.5% of the expert work, so the ceiling is small
  even at no cost.
- **Prompt speed** drops by about 4% in split mode (143 against 149), from the single staging buffer. Other modes are
  unchanged.
- **Greedy text:** N=0 is byte-identical to the unmodified build. N=1 changes the text: with the fused step off it
  first differs at byte 327, with the fused step on at byte 163 (both sessions, same positions). The resident layer
  computes experts with Strata's q8_1 path on the GPU instead of the CPU pool, and the fused step uses the kernel's
  two-term int8 input. Both outputs stay coherent. Raw: [strata/evidence/split/](strata/evidence/split/).

## RTX 3060

Same kernel, same GGUF file, same protocol as the 3050 sections above. **The 3050 rows here use the kernel after this
change. The 3060 rows, and the 3060 comparisons below, are the kernel before this change: they were not rerun.**
The 3060 is GPU 2 on the same host
(`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`), run under `/tmp/krata-gpu2.lock`, with nothing else on that
GPU. Each percentage is of the 3060's own peak. The 3060 numbers come from `test_qwen36_gguf.py` with
`PEAK_GB_S=360.0`, which is the peak measured by `bench/bw_peak.py`.

| | GB/s | % of 3060 peak |
| --- | ---: | ---: |
| Theoretical peak: 7501 MHz memory clock × 2 transfers × 192-bit bus | 360.0 | 100 |
| Measured: device-to-device copy of 512 MB (read plus write) | 331.3 | 92.0 |

Source: [`bench/bw_peak_rtx3060.json`](bench/bw_peak_rtx3060.json).

| Card | Run | Speed | ms per token (40 layers) | Bandwidth | % of own peak |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3050 (peak 224.0 GB/s) | decode, router included | 96.8 tok/s | 10.34 | 80.5 GB/s | 35.9% |
| RTX 3050 | kernel alone | 177.7 tok/s | 5.63 | 132.8 GB/s | 59.3% |
| RTX 3050 | prefill, router included | 96.8 tok/s | 10.33 | 80.5 GB/s | 35.9% |
| **RTX 3060** (peak 360.0 GB/s), before this change | decode, router included | **67.4 tok/s** | **14.846** | **56.0 GB/s** | **15.6%** |
| **RTX 3060**, before this change | kernel alone | **132.9 tok/s** | **7.527** | **99.3 GB/s** | **27.6%** |
| **RTX 3060**, before this change | prefill, router included | **68.0 tok/s** | **14.712** | **56.5 GB/s** | **15.7%** |

Sources: 3050 from [`bench/kernel_q4.json`](bench/kernel_q4.json) (`decode`, `kernel_only`, `prefill`; 7 runs,
medians, min and max in the JSON), 3060 from [`bench/kernel_q4_rtx3060.json`](bench/kernel_q4_rtx3060.json) (same keys,
3 runs, from the earlier session and not rerun for this table). Log: [`bench/test_qwen36_gguf_rtx3060.log`](bench/test_qwen36_gguf_rtx3060.log).

- **Correct on the 3060 (before this change):** max relative error 7.08e-07 against the `gguf` dequantizer, on layers
  0, 20, 34, 38 and 39.
- **Before this change, the kernel was faster in absolute time on the 3060 but at a lower share of peak.** It took
  7.53 ms per token on the 3060 against 9.06 ms on the 3050, but the 3060 has 360 GB/s of peak against 224 GB/s, so
  27.6% of the 3060's peak against 36.8% of the 3050's. The JSON does not show why the kernel gains less than the peak
  does. Whether the new kernel behaves the same on the 3060 is not measured.
- **Before this change, the router took a bigger share on the 3060.** Router-included decode minus kernel alone was
  7.32 ms of 14.85 ms on the 3060 (49%), and 4.48 ms of 13.54 ms on the 3050 (33%).
- **Prefill is still decode speed.** The kernel has no batched path, so prefill equals decode within 1%, as on the 3050.
- Real hidden states were not run on the 3060; the real-states section below is the 3050 only.
- The 3060 rows were not rerun in this change, so they have no min and max.

## Kernel on real hidden states

The synthetic rows above use unit-RMS random inputs. This section runs the same kernel on the MoE-block inputs that a
real prompt produces.

**How the inputs were captured.** llama.cpp build 12375 (commit `9d25e0014`, the build behind the `llama` tool), CPU
backend (`-ngl 0`, no CUDA in that build), on the same Q4_K_XL GGUF file. The prompt is
[`bench/capture/prompt.txt`](bench/capture/prompt.txt), 302 tokens of English prose. The eval-callback example is
replaced by [`bench/capture/dump_moe_inputs.cpp`](bench/capture/dump_moe_inputs.cpp), which writes for every layer:

- `attn_post_norm-<L>`: the MoE block input, the RMS-normed attention output, f32 `[302, 2048]`;
- `ffn_moe_topk-<L>`: the eight expert ids the router chose for each token, i32 `[302, 8]`.

Every token is marked as an output in the batch. Without that, llama.cpp keeps only the last token's rows in the final
layer. [`bench/capture/capture.sh`](bench/capture/capture.sh) builds and runs it; the log is
[`bench/capture/capture.log`](bench/capture/capture.log). The bf16 model is not on the host, so the transformers route
was not used. All 40 layers are in the capture.

**Result on the RTX 3050** ([`bench/real_states_bench.py`](bench/real_states_bench.py), log and JSON:
[`bench/real_states_3050.log`](bench/real_states_3050.log), [`bench/real_states_3050.json`](bench/real_states_3050.json)):

| Check | Result |
| --- | --- |
| Routing: our router (softmax, top-8) picks the same eight experts as llama.cpp | 12,080 of 12,080 token-layer pairs (302 tokens × 40 layers) |
| Correctness, 8 tokens per layer, all 40 layers, against the `gguf` dequantizer | max relative error 3.72e-04 (layer 16). Synthetic inputs, layers 0, 20, 34, 38 and 39: 1.19e-04 |
| Layers 0, 20 and 39 alone | 5.2e-05, 7.3e-05, 2.0e-05 |

| Inputs | Decode, router included | Kernel alone |
| --- | ---: | ---: |
| Real hidden states, 256 tokens per layer, 7 runs | 74.1 tok/s (74.1 to 74.2), 13.49 ms, 61.7 GB/s, 27.5% | 177.5 tok/s (177.2 to 178.0), 5.635 ms, 132.6 GB/s, 59.2% |
| Synthetic (the rows above) | 96.8 tok/s (96.5 to 96.8), 10.34 ms, 80.5 GB/s, 35.9% | 177.7 tok/s (176.9 to 177.7), 5.63 ms, 132.8 GB/s, 59.3% |

- Real sources: [`bench/real_states_3050.json`](bench/real_states_3050.json) for the real rows, and
  [`bench/kernel_q4.json`](bench/kernel_q4.json) for the synthetic rows. Both are 7 runs, but they were measured in
  separate sessions, so compare the kernel-alone columns. Decode uses the first 256 of the 302 captured tokens.
  Per-layer decode times for layers 0, 20 and 39 are 0.3362, 0.3356 and 0.3381 ms (`per_layer_ms.decode`), and
  kernel-only times are 0.140, 0.140 and 0.152 ms.
- The real-states script now uses the shared test library (`moe_testlib.py`). Its routing and error are unchanged, and
  its log is [`bench/real_states_3050.log`](bench/real_states_3050.log).
- Real routing does not change the time. The kernel reads the same eight experts per token either way, and all 40
  layers are on the GPU here. The expert-cache effect that issue #14 mentions is not measured: that needs experts
  held in RAM.
- The 3060 was not run on the captured inputs.

## Kernel on bf16 weights, for comparison

From the earlier runs, on the same card, with real Qwen3.6-35B-A3B bf16 weights (layers 0, 20 and 39) and synthetic
weights of the same shape. These were 3 runs in the earlier session, were not rerun, and have no min and max:

| | Per layer per token | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: |
| Real bf16 weights, router included in the time, expert bytes only | 0.412 ms | 137 GB/s | 61% |
| Synthetic bf16 weights, kernel alone | 0.328 ms | 173 GB/s | 77% |

bf16 rows need no unpacking, so the same kernel gets much closer to the card's bandwidth. A layer's bf16 experts
are 1.6 GB, though, so all 40 layers (64 GB) cannot be on an 8 GB card.

## Correctness

The quantized kernel matches the same MoE math on weights dequantized by the `gguf` package. The largest relative
error is 1.19e-4 in the 7-run benchmark, on layers 0, 20, 34, 38 and 39 with 8 tokens each (before the int8 change
it was 8.3e-7 in the same harness). Those layers cover every quant type in the file: Q4_K, Q5_K, Q6_K and Q8_0.
The int8 activations are the reason for the increase: one int8 term per 32 values gives 1.0e-2 to 2.9e-2 on these
layers, so the kernel keeps a second term for the rounding residual. The bf16 kernel is unchanged in its math and
gives 3.2e-7 against an fp32 reference in `test_active_moe.py`.

## llama.cpp offload sweep

`--n-cpu-moe N` keeps the experts of N layers on the CPU. One run each, not rerun, so no spread. 30 is the lowest value that fits 8 GB at 4k context
([`bench/llama_sweep.sh`](bench/llama_sweep.sh), [`bench/llama_sweep.txt`](bench/llama_sweep.txt), decode only,
earlier run):

| `--n-cpu-moe` | Decode | GPU memory |
| ---: | ---: | ---: |
| 40 (all experts on the CPU) | 21.1 tok/s | 3.0 GB |
| 34 | 22.9 tok/s | 5.9 GB |
| 30 | 24.7 tok/s | 7.7 GB |
| 29 and lower | out of GPU memory | |

## Strata start-up on 8 GB

Strata did not start at 32k context (out of GPU memory) or at 8k (88 MiB short for the buffers of the experts it
computes on the CPU). It started at 4k context with the `q4_0` KV cache, keeping 4.4 GiB of weights on the GPU.

## MTP drafting on the 3050 (#60)

Strata 0.1.62 source build, unmodified, 4k context, greedy, 256 tokens, 7 runs after a warm-up, GPU 0 lock per
server run. Method and all raw data: [mtp.md](mtp.md), [bench/mtp/raw/](bench/mtp/raw/). The MTP-off baseline is run
in the same session as the MTP rows.

| Session | Setting | Bench prompt | Code | Prose | List | Draft acceptance (bench) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | MTP off | 24.21 tok/s | 24.16 | 24.17 | 24.34 | |
| 1 | `--mtp 4` | 24.13 tok/s | 33.16 | 21.55 | 25.61 | 39.2% |
| 1 | `--mtp 2` | 28.49 tok/s | 34.79 | 28.90 | 31.54 | 55.4% |
| 2 | MTP off | 24.64 tok/s | 24.41 | 24.63 | 24.50 | |

- The GGUF's MTP block loads with or without drafting: `1.27 GiB of VRAM free` in every run, 7750 MiB used after load.
- The front end's `--mtp <folder>` form is ignored by this engine. `--mtp N` (drafts per step) is the working form.

### MTP follow-up: exactness, depths, prefill, long output (#60 part 2)

Session 3 (same build, same method). Decode is the benchmark prompt, 7 runs. Acceptance is accepted / offered drafts
from the engine log.

| Setting | Bench decode | Code decode | Bench acceptance | Code acceptance | Prefill, 2,393 to 2,398 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP off | 24.25 tok/s | 24.19 | | | 149.5 tok/s |
| `--mtp 1` | 29.26 tok/s | 31.35 | 71.8% | 86.9% | not run |
| `--mtp 2` | 27.44 tok/s | 33.62 | 55.4% | 80.1% | 145.0 tok/s |
| `--mtp 3` | 26.39 tok/s | 35.05 | 45.0% | 74.7% | not run |
| `--mtp 4` | 25.30 tok/s | 35.80 | 39.2% | 68.1% | 145.1 tok/s |

- **Greedy text is identical** to MTP off for all four prompts (bench 1,483 bytes, code 1,128, prose 1,088, list
  1,172) at depths 1, 2, 3 and 4. Compared with `cmp`-equal byte strings of the non-streamed greedy completions.
- **Prefill is about 3% slower with MTP on** (145 against 149.5 tok/s, depths 2 and 4).
- **Long output (1,024 tokens, a story prompt):** MTP off 23.54 tok/s (23.47 to 23.83), `--mtp 2` 27.14 tok/s
  (27.08 to 27.14), acceptance 56.8% over the 7 runs. Acceptance holds at the 256-token value (55%).
- The benchmark prompt ends at about 560 tokens and the first long prompt at 851, so neither reached 1,024.

## Limits of these numbers

- The kernel rows cover the MoE block only. The engines' rows also include the attention and linear-attention
  layers, the output head and sampling.
- The kernel rows assume every layer's experts are on the GPU. They take about 19.5 GB, so each layer was loaded
  and timed on its own and the times were added up.
- The synthetic rows use unit-RMS random hidden states. The real-states section repeats correctness and decode on
  captured inputs of one 302-token prompt, and gives the same timing.
- One card, one host, one model file.

## Layer-major prompt prefill (#84)

Behind `STRATA_Q36_LAYER_MAJOR=1` (default off). Each hybrid layer's experts are streamed once per prompt instead of once
per 512-token chunk. Node 0, RTX 3050, paired A-B-A (`bench/paired.py`, fast protocol), drift and gate reported in the
progress rows above. Full design, VRAM, PCIe and what is not done: [`layer_major.md`](layer_major.md).

| Test | Chunked (A1 / A2) | Layer-major (B) | Change | Verdict |
| --- | ---: | ---: | ---: | --- |
| Prefill 2,397 tokens | 145.30 / 145.20 tok/s | 753.20 tok/s | +418.6% | reliable (drift 0.07%) |
| Prefill 1,024 tokens | 127.10 / 126.70 | 357.30 | +181.6% | reliable (drift 0.31%) |
| Prefill 256 tokens | 112.40 / 111.70 | 111.50 | -0.49% | reliable, one chunk (same work) |
| Decode 256 tokens | 32.38 / 32.33 | 32.49 | +0.42% | reliable, decode path unchanged |

Greedy text on a 2,847-token prompt is identical on both paths (md5 `1d47f215`). Raw data:
`strata/layer-major/evidence/`. Host 1-minute load was 4.36 for the 1,024 and 256 pairs (indicative).

## Reproducing

On the host, with the toolchain from the [writeup](writeup.md#running-it):

```sh
cd kernels/active_moe
python bench/bw_peak.py
python bench/active_bytes.py /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 python test_qwen36_gguf.py   # writes kernel_q4.json

# RTX 3060 (GPU 2): the peak, then the kernel benchmark with that peak
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python bench/bw_peak.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 GGUF=/path/to/...gguf PEAK_GB_S=360.0 OUT=kernel_q4_rtx3060.json python test_qwen36_gguf.py

# Real MoE inputs (CPU capture, then the 3050 benchmark on them)
sh bench/capture/capture.sh /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf /path/to/capture
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CAPTURE=/path/to/capture GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 OUT=real_states_3050.json python bench/real_states_bench.py

strata launch --preset q36-3050 --yes --no-tui
python3 bench/bench_server.py http://127.0.0.1:8090 strata
strata launch --stop --preset q36-3050

llama serve -m /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1 --port 8091
python3 bench/bench_server.py http://127.0.0.1:8091 llama.cpp
```

## IQ2_XS, IQ3_XXS and IQ3_S (#12)

Correctness on the RTX 3050 (GPU 0): `python test_iq_formats.py`, the same MoE block with H = 2048, I = 512, E = 8,
K = 4 and 8 tokens. Max over tokens of max|y_kernel - y_ref| / max|y_ref|. Weights are random bytes with finite
fp16 scales (every bit pattern is a valid block). The reference is `gguf.quants.dequantize` for every type except
IQ3_XXS and IQ3_S, which use a numpy port of ggml's `dequantize_row_iq3_xxs` and `dequantize_row_iq3_s`. That port
matches the ggml C code, compiled from the vendored `ggml-quants.c`, with max relative difference 0.

| Case | Max relative error |
| --- | --- |
| Q8_0 | 4.33e-05 |
| Q4_K | 6.64e-05 |
| Q5_K | 4.50e-05 |
| Q6_K | 4.35e-05 |
| IQ2_XS | 3.95e-05 |
| IQ3_XXS | 4.10e-05 |
| IQ3_S | 4.25e-05 |
| mixed (IQ2_XS, Q6_K, IQ3_S gate/up/down; Q4_K, IQ3_XXS, Q8_0 shared) | 3.91e-05 |

Registers of `moe_fused` (`ptxas -v`, sm_86): the Q instantiation uses 102 registers and no spill, the same as
the kernel on origin/main. The IQ instantiation uses 128 registers with 92 bytes of spill stores and 136 bytes of
spill loads. The host picks the IQ instantiation only when a bank holds an IQ type.

Kernel time, Q instantiation, medians of 200 calls per run, K = 8, H = 2048, I = 512, rounds interleaved on the 3050
(`bench_ab.py`, not committed):

| Type | origin/main (ms) | this change (ms) |
| --- | --- | --- |
| Q8_0 | 0.1646 to 0.1667 | 0.1644 to 0.1667 |
| Q4_K | 0.1411 to 0.1420 | 0.1419 to 0.1420 |
| Q5_K | 0.1515 | 0.1514 to 0.1521 |
| Q6_K | 0.1691 to 0.1692 | 0.1691 |

The IQ instantiation has no timing yet. Its bytes per block are lower than Q4_K's, but its per-unit work is larger
and its register spill is not tuned. The timing rounds above cover the Q types only.
