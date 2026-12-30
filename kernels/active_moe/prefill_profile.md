# Where a whole-model prefill goes on the RTX 3050

Question: whole-model prefill of `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` runs at about 149 tok/s for a 2,397-token prompt
(Strata), while the fused MoE block alone runs at 2,061 tok/s. Where does the rest of the time go, and which
change would help most? This page answers with measurements of our own patched Strata build on one host (RTX 3050 on
PCIe 3.0 x8, one CPU socket). Method and scripts follow [`profile.md`](profile.md). Raw data is in
[`bench/profile/raw/prefill/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/profile/raw/prefill).

llama.cpp is not measured here (owner decision, 2026-11-20: profile our own build only).

## Summary

- **Prefill is PCIe-bound, and the cost is set by the prompt chunk, not by the prompt.** Strata streams every routed
  expert of all 40 layers to the GPU once per prompt chunk of 512 tokens (19.6 GB per chunk, 6.14 GB/s measured).
  One chunk takes 3.2 s. The copy engine is busy for 99.8% of a 2,397-token prefill (16.0 s). The GPU kernels take
  2.2 s of it.
- **Time model that fits all three measured lengths:** prefill time = ceil(n / 512) x 3.2 s. Predicted 3.2, 6.4 and
  16.0 s for 256, 1,024 and 2,397 tokens; measured 3.22, 6.45 and 16.05 s. A 256-token prompt costs the same as a
  512-token one.
- **8,000 tokens does not run on this card with this build.** The engine refuses contexts of 8,192 and 8,704 (0.36 GiB
  free after the model, 0.42 to 0.44 GiB needed). At 6,144 it starts, but the prompt staging buffer allocation fails. The
  largest context that starts with prefill is 4,096, the one used for the sweep.
- **The two levers that cut PCIe bytes both need VRAM the engine does not have.** A larger prompt chunk (`--prefill 1024`)
  is refused at 2,560 and 4,096 context (it needs 0.17 GiB free, 0.14 GiB is free). Keeping experts resident has no room:
  1.27 GiB is free, one layer of experts is 0.49 GB.
- **Ranking (estimates, section 6):** (1) stream each layer's experts once per prompt instead of once per chunk,
  est. 3 to 4.6x at 2,397 tokens, (2) a larger prompt chunk, est. 1.6x (1,024) to 2.3x (2,048) once VRAM allows it,
  (3) resident experts for 1 or 2 layers, est. about 5%, (4) overlap of copies and compute, est. up to 6%, (5) faster
  expert kernels, nothing until (1) or (2) is done.

## 1. Prefill tokens/s against prompt length

Strata, patched build (`kernels/active_moe/strata/cpu-path/strata-cpu-path.patch` on 58ee322), one CPU socket
(`numactl --cpunodebind=0 --membind=0`, `--cpu-threads 12`, `STRATA_NUMA_POOL=0`), context 4,096, GPU 0 under
`flock /tmp/krata-gpu0.lock`. Each row: 1 warm-up, then 7 timed runs. Each run uses a new random id line, so no prefix
cache is reused. Prompt length is the server's `usage.prompt_tokens`. tok/s = prompt tokens / time to first token.

| Prompt tokens (exact, per run) | Prefill tok/s, median (min to max) | Time to first token | Chunks (512) | Note |
| ---: | ---: | ---: | ---: | --- |
| 256 (254 to 259) | 80.0 (78.8 to 80.3) | 3.22 s | 1 | one chunk, same copy as 512 |
| 1,024 (1,020 to 1,025) | 158.8 (158.5 to 159.0) | 6.45 s | 2 | |
| 2,397 (2,395 to 2,399) | 149.4 (149.1 to 149.6) | 16.05 s | 5 | the bench prompt length |
| 8,000 | not measured | | 16 | does not start at 8k context, see section 5 |

Context 2,560 (screening, 3 runs, same build): 2,397 tokens at 149.7 tok/s (149.7 to 149.8), so the 4,096 context
does not change the speed.

Dual-socket runs before the single-socket rule (superseded, kept in `raw/prefill/superseded-dual-socket/`,
same build and context): 78.5 (256), 156.6 (1,024), 146.9 (2,397) tok/s, 5 runs each. The single-socket numbers are
within 2%, which is what a copy-bound run predicts.

Host drift, from `uptime` and `nvidia-smi` before and after each run (in `raw/prefill/`): 1-minute load 9.0 at the start
of the final sweep and 1.1 at the end, GPU clock idle at 210 MHz before the run. The other workers' jobs share the
host and the lock; the traced runs and the sweep used the same single-socket setup.

## 2. Time split per prefill (nsys, one request per trace)

Each trace holds one request: `nsys start` and `nsys stop` bracket it, and the request ran after one warm-up. The
calibration requests the client sends to pick the prompt length are outside the window
(`prefill_lengths.py --fixed-plan`). Split by `prefill_split.py`
([`raw/prefill/nsys-node0-4096/split_*.json`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/profile/raw/prefill/nsys-node0-4096)).

| Per prefill request | 261 tokens (1 chunk) | 2,404 tokens (5 chunks) |
| --- | ---: | ---: |
| Span, first to last GPU record | 3.21 s | 16.03 s |
| PCIe host to device, bytes | 19.6 GB | 98.2 GB |
| PCIe host to device, busy (union) | 3.20 s (99.6%) | 15.99 s (99.8%) |
| PCIe device to host, bytes | 0.04 MB | 0.2 MB |
| GPU kernels, busy (union) | 0.35 s (11%) | 2.23 s (14%) |
| CPU expert compute | 0 (prefill runs the experts on the GPU) | 0 |
| Idle, no kernel and no copy | 0.004 s (4 gaps over 20 us) | 1.0 s (6 gaps over 20 us) |

GPU kernel time by group (sum over the request, 2,404 tokens; groups are a reading of the kernel names,
`prefill_split.py` `CATEGORIES`):

| Group | Kernel time | Calls | Per layer (40 layers) |
| --- | ---: | ---: | ---: |
| Expert MoE kernels (`fused_q36::native_kernel`, `k_moe_out`) | 1.13 s | 1,000 | 28 ms |
| Dense GEMM (cutlass and cuBLAS fp16, fp32 sgemm for small ones) | 0.55 s | 2,650 | 14 ms |
| Linear attention, gated delta net (`k_gdn_seq_cols`, `k_gdn_norm`, `k_conv_seq`) | 0.30 s | 450 | 10 ms (30 layers) |
| Dequant and f32 to f16 conversion | 0.14 s | 2,100 | 3 ms |
| Full attention (softmax, split-K) | 0.03 s | 150 | 3 ms (10 layers) |
| Norm, elementwise, router, other | 0.07 s | | |

What this says about the three layer types in the question. The expert kernels are the largest GPU group, and per
layer they cost about 28 ms per prompt (5.6 ms per layer per chunk). Full attention is small. Linear attention is 10 ms per layer, serial over
tokens within a chunk, so it is latency bound in all likelihood; this was not checked with a profiler counter
(`ncu` was not run). Nothing in these numbers says a layer is compute bound at 2,404 tokens, and the copy stream hides all
of them anyway.

## 3. Bytes over PCIe

- Per chunk: all 256 experts of each of the 40 layers, 486.6 MB per layer (gate, up and down, Q4_K to Q6_K), so
  19.6 GB per chunk (18.3 GiB). Each layer's experts are one staged copy (`486604800` bytes, 200 copies in the
  2,404-token trace).
- The chunk count does not depend on how full the chunk is: a 261-token prompt streams the same 19.6 GB as a 512-token
  one. A chunk streams every expert, because 512 tokens x 8 routes touch nearly all 256 experts of each layer.
- Per prompt token at 512-token chunks: 40.9 MB (98.2 GB for 2,404 tokens). Copy rate while streaming: 6.14 GB/s
  (19.64 GB in 3.198 s; the PCIe 3.0 x8 link measured in `profile.md` section 2 is about 6 GB/s).
- The staging buffers are 2 x 0.55 GB (`1.10 GiB staging` in the engine log, the engine sizes them to the largest
  layer, which may include the MTP block; not checked).

## 4. Overlap

The GPU is busy 14% of the time. Kernel and copy overlap is already good (idle 1.0 s of 16.0 s), so there is no
schedule problem. The only way to a faster prefill is fewer bytes, or a faster copy. The copy is at the link limit.

## 5. Why 8,000 tokens is not measured

| Context (`--max-context`) | Result | Log line (`raw/prefill/limits/`, and the probe logs) |
| ---: | --- | --- |
| 8,704 | refused at start | "a context of 8704 tokens does not fit ... needs 0.44 GiB and only 0.36 GiB is free after the model" |
| 8,192 | refused at start | "needs 0.42 GiB and only 0.36 GiB is free after the model" |
| 6,144 | loads (1.18 GiB free), then exits | `cudaMalloc(&E.stage[b], max_layer + kMmqTail) failed: out of memory` |
| 4,096 | starts, 1.27 GiB free after staging | used for every measurement above |

The refusal at 6,144 matters: the engine's message suggests 6,144 tokens fit, but the staging allocation is not in that
count. So an 8,000-token prompt cannot run on this build on the 3050. Strata's own launch record uses 4,096.

Also refused: a 1,024-token prompt chunk. At 2,560 context the engine needs 0.17 GiB for conversation memory and has 0.14
GiB after the model; at 4,096 the same check fails (0.24 GiB needed). A 2,048 chunk was not tried (it needs more).

## 6. Ranked candidates (estimates, not measured)

Every number below is an estimate built from the measured 6.14 GB/s copy rate and the 2.2 s of GPU kernel time. None of
them is a result. Each assumes copy and compute overlap as they do now, unless the row says otherwise.

| # | Candidate | Basis (measured) | Best case, 2,397 tokens (est.) | Main risk |
| ---: | --- | --- | ---: | --- |
| 1 | Layer-major prompt order: stream each layer's experts once per prompt, run all prompt chunks through that layer before the next layer | 19.6 GB per chunk; 5 chunks now | copy 3.2 s total, kernels 2.2 s overlapped: about 3.5 to 5.5 s, so 440 to 690 tok/s (3.0 to 4.6x) | the hidden state of all tokens per layer must stay on the GPU: 2,404 x 2,048 x 4 bytes = 19.7 MB per buffer (hidden 2,048 from `moe_fused_q36.hpp`), so VRAM is not the issue; GDN and attention state order must hold; no change for prompts up to 512 tokens |
| 2 | Larger prompt chunk: 1,024 (or 2,048) tokens instead of 512 | 19.6 GB per chunk, so bytes fall by the chunk ratio | 1,024: 3 chunks, 9.6 s, about 250 tok/s (1.6x); 2,048: 2 chunks, 6.4 s, about 375 tok/s (2.3x) | refused today: 0.14 GiB free against 0.17 needed at 2,560 context; needs the staging pair (1.10 GiB) or the attention score buffer (256 MB) to shrink |
| 3 | Keep 1 or 2 layers of experts resident for prefill | 0.49 GB per layer, 1.27 GiB free | 2 of 40 layers: 5% fewer bytes, about 5% faster | VRAM is used by the decode path too; small |
| 4 | Better copy and compute overlap | copy busy 99.8%, idle 1.0 s | at most 1.0 s (6%) | little left to hide |
| 5 | Faster expert kernels (batched INT8, PR #56 and #62) | expert kernels 1.13 s of 2.2 s GPU | 0 now (copy bound). After 1 or 2 with no overlap: 10 to 30% | only pays after 1 or 2 |

Ranking: 1 first. It removes most of the bytes with no VRAM change, and it reuses the staging path that exists. 2 is a
smaller change to the loop but needs VRAM this build does not have. 3 and 4 are small. 5 does nothing while the copy
bounds the run, so the INT8 kernel work only helps after 1 or 2. The 8,000-token prompt is not in the
estimate, because it cannot start.

## 7. Method and files

- Build: `Strata 0.1.62` source at 58ee322 with `strata/cpu-path/strata-cpu-path.patch`, built as in `strata/BUILD.md`
  (`cmake` 4.4.5, nvcc 12.8, gcc 14, Release, CUDA arch 86). Copy in `~/krata-work/prefill-profile/` on the GPU host.
  The shared Strata tree, the installed Strata and Docker were not touched.
- Server: the launch record of preset `q36-3050` with `--max-context` changed and `--kv q4_0 --cpu-threads 12`, started by
  the source tree's front end, under `numactl --cpunodebind=0 --membind=0` with `STRATA_NUMA_POOL=0`.
- Scripts (`bench/profile/`): `prefill_lengths.py` (prompt lengths and the timed client, reuses `bench/bench_server.py`),
  `prefill_run.sh` (server start, sweep or nsys trace, stop; GPU lock inside the caller), `prefill_split.py` (per-request
  split from an nsys SQLite export, reuses `nsys_split.py`).
- Raw data (`bench/profile/raw/prefill/`): `final7-node0-4096/` (the 7-run sweep), `nsys-node0-4096/` (the traces' split
  JSON, request timings, engine log), `screen-ctx2560/` (screening at 2,560 context, and the refused 1,024 chunk log),
  `limits/` (the refusals at 6,144 and 8,192), `superseded-dual-socket/`.
- The nsys reports (`strata-am_prefill_256.nsys-rep`, `strata-am_prefill_2397.nsys-rep`, 1.9 MB each) are on the GPU host
  under `~/krata-work/prefill-profile/out/nsys-node0-s4096/`.

## 8. Limits

- Strata only. llama.cpp was not measured (owner decision).
- 8,000 tokens not measured (cannot start, section 5). The chunk-size lever (candidate 2) is estimated only, since
  `--prefill 1024` cannot start.
- Kernel groups come from kernel names, not from layer timers. The per-layer figures divide group totals by layer count.
- No compute counters (`ncu`) and no CPU trace; "compute bound" was not tested.
- One card, one host, one model file. The GPU was shared with other workers, under the lock; the lock is held for each
  run, not for each request inside a run.
- The MTP block is loaded in every run (the GGUF has it, and the engine has no switch for it here). It may set the size of
  the staging buffers. Not checked.
