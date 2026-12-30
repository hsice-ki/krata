# Where a whole-model decode token goes on the RTX 3050 (issue #55, step 1)

Question: whole-model decode of `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` takes about 37.5 ms per token on this card, and the
fused MoE block alone (all experts on the GPU) takes 6.3 ms. Where do the other ~31 ms go, and which step-2 candidate
gains the most? This page answers with measurements from one host (RTX 3050 on PCIe 3.0 x8, 2 x Xeon E5-2650 v4,
48 threads, 2 NUMA nodes). Raw data is in [`bench/profile/raw/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/profile/raw). Scripts are in
[`bench/profile/`](bench/profile/).

## Summary

- **About two thirds of a token is GPU idle time, and it is the CPU expert layers.** In both engines the GPU is busy
  for about 15 ms of a 42 to 43 ms traced token (nsys). The other 27 ms are idle gaps, and they sit almost entirely
  in the layers whose experts run on the CPU. Each such layer costs about 0.7 to 0.9 ms of idle time.
- **The per-layer gap is the CPU expert phase plus its synchronization.** Each CPU layer moves about 65 KB to the
  host and 8 KB back over PCIe (about 0.45 ms per token in total, so PCIe is not the limit). The CPU reads about
  15 MB of Q4_K expert weights per layer. At the measured per-node DRAM read rate (34 GB/s with 12 threads) that
  takes about 0.46 ms, and with both nodes (66 GB/s) about 0.23 ms. The gap is 0.7 to 0.9 ms, so the CPU path gets
  roughly 17 to 22 GB/s out of the memory it could reach. How much of the rest is compute and how much is synchronization was
  not measured (see limits).
- **Expert routing is skewed, but a fixed hot set does not transfer between prompts.** A 3 GB hot set chosen from
  three prompts hits 27 to 28% of CPU-expert activations on three other prompts. The best possible set chosen from
  the test prompts themselves hits 59 to 64%. LRU hits 72 to 79%, but each miss costs a 1.9 MB PCIe copy.
- **Ranking (estimates, section 5):** (1) make the CPU expert path reach the DRAM limit, (2) multi-token verify with
  the measured expert reuse, (3) a hot expert set in spare VRAM, (4) freeing VRAM for more fully resident layers,
  (5) LRU with PCIe copies, (6) overlap, (7) fused kernel on resident experts.

## 1. Per-token time split

Both engines were run on the 3050 under `flock /tmp/krata-gpu0.lock`. Two runs per engine:

- **Untraced** (`bench_server.py`, 7 runs of 256 tokens): the speed as the table reports it.
- **nsys-traced**: one 128-token greedy decode, with `nsys profile --trace=cuda,osrt --cuda-graph-trace=node`. nsys
  adds about 10% to the token time (43.1 ms against 39.4 ms untraced for llama.cpp). The split below comes from the
  traced run, so its per-part numbers are a few percent high.

Token boundaries: llama.cpp ends a token with a copy of the 248k-value logits (about 1 MB). Strata copies a 4-byte
token id. The first two tokens of each trace are dropped, and the prefill is outside the window.

| Per decode token, RTX 3050, Qwen3.6 Q4_K_XL | llama.cpp `--n-cpu-moe 30` | Strata (unmodified 0.1.62 source build, 0 of 256 experts in VRAM) | Tool |
| --- | ---: | ---: | --- |
| Token time, untraced | 39.4 ms (25.4 tok/s) | 41.0 ms (24.4 tok/s) | bench_server.py, 7 runs |
| Token time, nsys-traced | 43.1 ms | 42.0 ms | nsys (kernel and copy records) |
| GPU kernel busy (union of kernel intervals) | 14.7 ms | 14.2 ms | nsys |
| PCIe copy busy (host to device plus device to host) | 0.60 ms | 0.61 ms | nsys (memcpy records) |
| Host to device, per token | 1.97 MB in 0.37 ms | 2.62 MB in 0.51 ms | nsys |
| Device to host, excluding the logits or token id | 0.25 MB in 0.08 ms | 0.33 MB in 0.10 ms | nsys |
| GPU idle (no kernel, no copy) | 27.8 ms | 27.2 ms | nsys (derived) |
| Number of idle gaps longer than 20 us | 68 | 42 | nsys |
| CPU expert time | not traced; estimated 6.9 to 13.8 ms (section 3) | not traced; estimated 9.2 to 18.4 ms | estimate from the CPU bandwidth test |

Where the GPU idle time sits (per token, mean of the traced tokens, nsys layer split; layer boundaries are the router
kernels, `topk_moe_cuda` for llama.cpp and `k_route_group` for Strata):

| Group | Layers | Span | GPU busy | GPU idle | Host to device |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp, head (embedding, first norm) | before 0 | 1.9 ms | 0.4 ms | 1.5 ms | 0 |
| llama.cpp, experts on the CPU | 0 to 29 (30 layers) | 35.1 ms | 8.9 ms | 26.3 ms | 1.97 MB |
| llama.cpp, experts on the GPU | 30 to 38 (9 layers) | 3.4 ms | 3.3 ms | 0.1 ms | 0 |
| llama.cpp, last layer with output head | 39 | 2.7 ms | 2.7 ms | 0 | 0 |
| Strata, head | before 0 | 0.3 ms | 0.3 ms | 0.1 ms | 0 |
| Strata, experts on the CPU | 0 to 38 (39 layers) | 38.2 ms | 11.7 ms | 26.5 ms | 2.56 MB |
| Strata, last layer with output head | 39 | 3.4 ms | 2.9 ms | 0.6 ms | 0.07 MB |

Per CPU layer the pattern is the same in both engines: about 0.31 ms of GPU kernels (router, attention or linear
attention, norms, the shared expert), then a host round trip, then about 0.7 to 0.9 ms with the GPU idle. In llama.cpp
the 30 layers with CPU experts have a gap of 0.88 ms each; the 9 layers with GPU experts have 0.01 ms each. Strata's
CPU layers have 0.68 ms each. The three-token timeline per layer is in `bench/profile/raw/llama/layers.json` and
`raw/strata/layers.json`.

Untraced numbers from this session, for the record: llama.cpp 25.40 tok/s (min 25.29, max 25.57) and prefill
220 tok/s; Strata (unmodified build, `STRATA_DECODE_TIMING` on) 24.38 tok/s (min 23.96, max 24.54) and prefill
149.5 tok/s. The Strata decode is lower than the 26.65 tok/s in the Progress table, and a first attempt gave 24.55 with
the same build. The raw file of that attempt was overwritten, so only the 24.38 run is kept. No Progress row was added,
because this page measures and does not change the code path. The llama.cpp prefill (220 tok/s) differs from the
164 tok/s in the Progress table; that build and flags were not compared here.

## 2. PCIe link and transfers

`nvidia-smi -q` on GPU 0 (before the test): link generation 1 and width x8 at idle, maximum generation 3 and width x16.
During the copies the link reported generation 3, width x8, so the card runs at PCIe 3.0 x8 (about 7.9 GB/s theoretical).
Copies with `torch` and CUDA events, 5 warm-up and 50 timed copies per case ([`pcie_bw.py`](bench/profile/pcie_bw.py),
raw: [`raw/pcie_bw.json`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/bench/profile/raw/pcie_bw.json)):

| Size | Host memory | Direction | Median GB/s (min to max) | Median ms per copy |
| ---: | --- | --- | ---: | ---: |
| 2 MB | pinned | host to device | 5.39 (4.87 to 5.59) | 0.39 |
| 2 MB | pinned | device to host | 5.93 (4.12 to 6.00) | 0.35 |
| 2 MB | pageable | host to device | 4.48 (4.18 to 4.53) | 0.47 |
| 2 MB | pageable | device to host | 4.12 (3.89 to 4.24) | 0.51 |
| 64 MB | pinned | host to device | 6.08 (6.00 to 6.10) | 11.04 |
| 64 MB | pinned | device to host | 6.55 (5.98 to 6.57) | 10.25 |
| 64 MB | pageable | host to device | 5.86 (4.43 to 5.91) | 11.45 |
| 64 MB | pageable | device to host | 6.30 (5.55 to 6.43) | 10.65 |

Streaming one 1.9 MB expert to the GPU takes about 0.31 ms (pinned, 64 MB rate). Streaming the 8 experts of one CPU
layer would take about 2.5 ms, against 0.9 ms for computing them on the CPU. Weight streaming on a miss is therefore
only worth it when most accesses hit (section 4).

## 3. CPU side: Q4_K matvec and DRAM bandwidth

Test: [`cpu_matvec.cpp`](bench/profile/cpu_matvec.cpp), ggml's own AVX2 Q4_K kernel (`vec_dot` from
`ggml_get_type_traits_cpu`), activation in Q8_K as in llama.cpp. Each expert is three 512 x 2048 or 2048 x 512 Q4_K
matrices, 1.77 MB in total. The real down projection is Q5_K or Q6_K and about 20% larger, so the real per-layer
figure is about 15.2 MB for 8 experts (the Q4_K estimate here is 14.2 MB; the layer estimates use 15.2 MB).
Pool memory is first-touched by threads pinned to the node. Raw: [`raw/cpu_matvec.jsonl`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/bench/profile/raw/cpu_matvec.jsonl).

| Test | Threads | NUMA nodes | GB/s (median; min to max) | Notes |
| --- | ---: | --- | ---: | --- |
| Matvec over a 170 MB pool (DRAM) | 1 | node 0 | 6.73 (6.60 to 6.76) | 12.0 G weights/s |
| Matvec over a 170 MB pool (DRAM) | 12 | node 0 | 33.33 (32.82 to 33.65) | one logical CPU per physical core |
| Matvec over a 170 MB pool (DRAM) | 24 | node 0 | 33.27 (33.21 to 33.36) | all logical CPUs of node 0 |
| Matvec over a 170 MB pool (DRAM) | 1 | node 1 | 6.88 (6.87 to 6.89) | |
| Matvec over a 170 MB pool (DRAM) | 12 | node 1 | 33.03 (33.02 to 33.50) | |
| Matvec over a 170 MB pool (DRAM) | 24 | node 1 | 33.14 (32.88 to 33.31) | |
| Matvec over a 170 MB pool (DRAM) | 24 | both (12 + 12) | 66.75 (66.49 to 66.82) | |
| Matvec over a 170 MB pool (DRAM) | 48 | both (24 + 24) | 66.09 (65.86 to 66.21) | |
| Read-only AVX2 sum of the same pool (achievable DRAM read) | 1 | node 0 | 9.66 (9.64 to 9.67) | |
| Read-only AVX2 sum | 12 | node 0 | 33.81 (33.77 to 33.83) | |
| Read-only AVX2 sum | 24 | both | 65.31 (63.68 to 67.03) | 48 threads: 66.50 |
| Matvec on a 590 KB matrix (L3 resident) | 1 | node 0 | 9.50 (8.41 to 9.63) | 16.9 G weights/s: compute bound per core |
| Matvec on a 590 KB matrix (L3 resident) | 12 | node 0 | 76.06 (75.47 to 76.13) | 135 G weights/s |

Reading:

- **One thread is compute bound.** A resident matvec runs at 9.5 GB/s of weight bytes per core, and the streamed
  matvec gets 6.7 GB/s. A single thread cannot saturate DRAM, which is why more threads help.
- **One NUMA node is bandwidth bound at 12 threads.** The read-only sum reaches 33.8 GB/s on node 0 with 12 threads and
  does not grow with 24. The matvec saturates at the same value.
- **Both nodes together double the ceiling** (66 GB/s), but only with threads on both nodes and data on both nodes.
- **Theoretical DDR4 bandwidth.** The E5-2650 v4 supports DDR4-2400 in four channels per socket, which is 76.8 GB/s
  per socket (Intel specification). The DIMM population could not be read (`dmidecode` needs root), so this is the CPU
  limit, not a measured DIMM figure. The measured node ceiling is 44% of that limit.
- **Conclusion for a CPU expert layer.** 15.2 MB per layer takes 0.46 ms at one node's ceiling and 0.23 ms at both
  nodes' ceiling. The observed 0.68 to 0.88 ms per layer is 17 to 22 GB/s effective, so the CPU path is bandwidth-bound
  in principle, but it reaches less than the available ceiling. Whether the rest is threads that wait, the result copy,
  or the synchronization was not measured.

## 4. Routing skew from real decode routes

Routes: 1,439 greedy decode tokens (256 tokens for five prompts, 159 for one), 40 layers, top-8 experts each, from
llama.cpp 9d25e0014 on the CPU (`llama-eval-callback`, extended in [`route_capture.cpp`](bench/profile/route_capture.cpp);
driver [`run_routes.sh`](bench/profile/run_routes.sh); prompts [`prompts/`](bench/profile/prompts/)). The capture is
CPU only, so it does not touch the GPU, and the routes come from the Q4_K model itself. The prompts use the ChatML
template with thinking off, as the benchmark does. Raw routes: [`raw/routes/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/profile/raw/routes).

Hot-set design: the budget is G GB at 1.9 MB per expert (G = 0.5, 1, 2, 3 gives 263, 526, 1,052 and 1,578 slots).
Split A is prompts p1 to p3 (tune) and test p4 to p6; split B is the reverse. "Static" keeps the most-used
(layer, expert) pairs of the tune prompts. "Oracle" is the same rule with the test prompts (an upper bound a
real system cannot reach). "LRU" is a least-recently-used cache of slots, filled on demand, carried across prompts.
Only the CPU layers count: 0 to 29 for llama.cpp (240 activations per token), 0 to 39 for Strata (320 per token).

Hit rate of the VRAM set, llama.cpp configuration (CPU layers 0 to 29; mean of the two splits):

| VRAM budget | Slots | Static, from other prompts | Oracle (same prompts) | LRU (on demand) | Est. ms saved per token, static (est.) | Est. ms saved, oracle (est.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 GB | 263 | 4.0% | 22.5% | 39.4% | 1.0 | 5.9 |
| 1 GB | 526 | 9.3% | 34.3% | 52.1% | 2.5 | 9.1 |
| 2 GB | 1,052 | 18.5% | 50.0% | 65.8% | 4.9 | 13.2 |
| 3 GB | 1,578 | 27.7% | 61.5% | 75.2% | 7.3 | 16.2 |

Per-split values (static / oracle / LRU, %): split A (p1 to p3 tune, p4 to p6 test, 671 tokens): 0.5 GB 4.2 / 20.7 /
36.9; 1 GB 9.1 / 32.0 / 48.3; 2 GB 18.1 / 47.8 / 62.2; 3 GB 26.9 / 59.5 / 71.9. Split B (p4 to p6 tune, p1 to p3 test,
768 tokens): 0.5 GB 3.7 / 24.3 / 41.8; 1 GB 9.6 / 36.6 / 55.8; 2 GB 18.8 / 52.1 / 69.5; 3 GB 28.5 / 63.5 / 78.5.
A layer-balanced static set (N/30 slots per layer) is 1 to 7 points lower than the global set in every row, so the
global set is used.

Strata configuration (all 40 layers on the CPU, 320 activations per token): static 3.6 / 2.9% at 0.5 GB, 7.3 / 6.9% at
1 GB, 13.9 / 14.9% at 2 GB, 20.9 / 21.7% at 3 GB; oracle 17 / 20% at 0.5 GB and 51 / 55% at 3 GB. Strata reported
1.27 GiB free on the GPU after its buffers, so its spare budget is about 1.3 GB, which is between the 1 GB and 2 GB rows.

Concentration (all six prompts and all 40 layers, 460,480 activations): the top 1,024 (layer, expert) pairs of 10,240 cover 34% of all
activations, the top 2,048 cover 52%. In a single layer, the 8 most used experts cover 15% on average (7 to 20%), the
32 most used cover 39% (22 to 50%). The skew is real, but it belongs to the prompt: a set that is hot for one prompt
set covers much less on another.

Expert reuse across consecutive tokens (for multi-token verify; CPU layers 0 to 29, all windows of the same prompt):

| Window (tokens) | Distinct experts per layer | CPU expert work per token, relative to 8 | Work saved per token |
| ---: | ---: | ---: | ---: |
| 1 | 8.0 | 1.00 | 0% |
| 2 | 12.8 | 0.80 | 20% |
| 3 | 16.9 | 0.70 | 30% |
| 4 | 20.6 | 0.64 | 36% |
| 8 | 33.0 | 0.52 | 48% |

LRU needs a copy per miss. A miss costs about 0.31 ms of PCIe (1.9 MB at 6.1 GB/s), while computing the expert on the
CPU costs about 0.11 ms (0.88 ms per layer over 8 experts). Serial copies therefore pay off only above a hit rate of
about 65%. Only the 2 GB and 3 GB rows pass that bar (66% and 75%), and at 3 GB the estimate is about 7.8 ms saved per
token (estimate, PCIe serialized, GPU time and cache bookkeeping ignored).

## 5. Estimates per candidate (step 2 of #55)

All gains are estimates built from the measured numbers above. None of them is a measured result. The per-expert CPU
cost (0.11 ms for llama.cpp, 0.085 ms for Strata) is the CPU layer's idle time divided by its 8 experts, so it already
includes synchronization and copies. Each candidate lists the best case, which assumes everything in the model holds,
and a realistic case.

| # | Candidate | Basis (measured) | Best case per token (est.) | Realistic per token (est.) | Main risk |
| --- | --- | --- | ---: | ---: | --- |
| 1 | CPU expert path to the DRAM limit: NUMA-local experts on both nodes, thread placement, fewer syncs | 0.88 ms per CPU layer against 0.23 to 0.46 ms at the DRAM ceiling (sections 1 and 3) | 12.6 to 19.5 ms | 6 to 10 ms | synchronization cost may not shrink; both nodes must hold data |
| 2 | Multi-token verify (MTP or draft tokens) on the same CPU path | expert reuse of 20% (2 tokens) and 36% (4 tokens); CPU phase about 26 ms | about 1.2x decode speed at 70% acceptance (2 to 4 tokens) | 1.07x at 50% acceptance (2 tokens); 1.2x at 70% | acceptance is not measured here; drafter cost not included |
| 3 | Hot expert set in spare VRAM (static, chosen from other prompts) | 27.7% hit at 3 GB, 0.11 ms saved per hit | 16 ms at 3 GB (oracle, not reachable online) | 7.3 ms gross at 3 GB; about 2.5 ms in Strata's 1.3 GB spare | llama.cpp has no spare VRAM: 3 GB means dropping about six GPU layers (about 5.3 ms) |
| 4 | Free VRAM for more fully resident layers (KV format, buffers, output head) | one resident layer saves 8 activations, 0.88 ms, for 0.49 GB | about 1.8 ms per GB | 0.8 ms per 0.5 GB freed | the KV and buffer sizes were not measured here |
| 5 | LRU cache with PCIe copies on miss | 75% hit at 3 GB; a miss costs 0.31 ms of PCIe | 7.8 ms at 3 GB, serialized copies | negative at 1 GB and below | PCIe is the limit; needs the 3 GB spare VRAM as well |
| 6 | Overlap CPU experts with GPU work | GPU busy 0.31 ms per CPU layer, but the next layer depends on the expert output | at most about 1 ms (only the shared expert and independent work) | about 0.5 ms | the dependency chain allows little overlap |
| 7 | Fused kernel on the GPU-resident experts | resident layers already take 0.39 ms each; fused kernel measured no gain at one layer | about 1 ms | about 0 | GPU time is not on the critical path |

Ranking: 1 first, because it removes the largest and best-measured cost (26 ms of CPU phase per token) and needs no
new model behavior. 2 next: the reuse is measured, but the acceptance rate is not, and it can make the whole token
faster by amortizing the same CPU phase. 3 and 4 are the same kind of trade: VRAM for CPU work. Per GB, a static hot
set saves about 2.4 ms against about 1.8 ms for a fully resident layer, so the hot set is the better use of VRAM,
but only if VRAM is free. 5 is worse than 3 at every budget that is realistic for the card. 6 and 7 are small
because the GPU is not the bottleneck.

## 6. Limits

- No CPU-side trace. `perf_event_paranoid` is 4, so unprivileged `perf` is expected to be refused (not tried). The CPU expert time is an estimate from the
  bandwidth test and the GPU idle gaps. The split between compute, synchronization and host copies inside a gap
  was not measured.
- nsys adds about 10% to the token time. The split is taken from the traced run, so the per-part numbers are a
  few percent high, and the untraced totals are in section 1.
- The host was shared with other workers during the runs (load average 4 to 6 during the bandwidth test). The GPU
  runs used the lock. The CPU bandwidth test and the routing capture ran with no GPU job of this task, but other
  processes may have used memory bandwidth.
- Routing: 1,439 tokens from six prompts (three per split). Hit rates have a spread of about 1 to 2 points between the
  two splits. The routes come from the CPU capture of the same GGUF, not from the GPU run. The capture is greedy
  with thinking off; the benchmark prompt was not used.
- Strata: with `STRATA_DECODE_TIMING=1` the engine printed no per-window timing line in this configuration, so the
  Strata split is from nsys only (the engine's own CPU and PCIe counters were not available here).
- One card, one host, one model file. The llama.cpp `~/.local/bin/llama` binary was used for the traced and untraced
  runs. The routing capture uses a separate build of llama.cpp 9d25e0014 (the commit of `capture.sh`).
- Expert size: the real gate and up are Q4_K (0.59 MB each); down is Q5_K or Q6_K (0.72 to 0.86 MB). 1.9 MB is the
  mean. The microbench used 1.77 MB (Q4_K down), which is why the layer figure is 14.2 MB there and 15.2 MB elsewhere.

## 7. Files

- Scripts (in [`bench/profile/`](bench/profile/)):
  - `pcie_bw.py`: H2D and D2H bandwidth of 2 MB and 64 MB, pinned and pageable, with link sampling.
  - `cpu_matvec.cpp`: Q4_K matvec and read bandwidth per NUMA node (build line in the file).
  - `route_capture.cpp`, `prompts/`, `run_routes.sh`: decode routes on the CPU (replaces the eval-callback example).
  - `analyze_routes.py`: hit rate by budget, LRU, oracle; `reuse_routes.py`: expert reuse across tokens.
  - `llama_nsys_decode.sh` (traced llama.cpp decode; `decode_once.py` sends the request), `nsys_split.py` (per-token
    split), `nsys_layers.py` (per-layer split).
  - `strata_profile.sh`: Strata timers pass and nsys pass around one decode.
  - `decode_once.py` and `strata_profile.sh` import `bench_server.py` from the folder above (`bench/bench_server.py`)
    and expect it next to them. The untraced llama.cpp run is `llama serve -m <gguf> -ngl 99 --n-cpu-moe 30 -c 4096
    -fa on --parallel 1 --port 8091` followed by `python3 bench/bench_server.py http://127.0.0.1:8091 llama.cpp`.
  - Build of `cpu_matvec`: `g++ -O3 -march=native -std=c++20 -pthread cpu_matvec.cpp` with the ggml headers and
    libraries of a llama.cpp 9d25e0014 CPU build (the top of the file has the flags). Use the system g++; the conda
    linker failed on `sqrtf@GLIBC_2.43`.
- Raw data (in [`bench/profile/raw/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/profile/raw)): `pcie_bw.json`, `cpu_matvec.jsonl`,
  `routes/` (six route files and capture logs), `routes_analysis_cpu30.*`, `routes_analysis_cpu40.*`,
  `reuse_routes_cpu30.txt`, `reuse_routes_cpu40.txt`, `llama/` (untraced bench, traced decode, split and layer JSON,
  server log), `strata/` (untraced bench, decode, split and layer JSON, engine logs, configs).
- The nsys reports (`llama_decode.nsys-rep`, 8 MB; `strata_decode.nsys-rep`, 34 MB) are on the GPU host under
  `~/krata-work/profile-whole-model/` and are not in the repo.
