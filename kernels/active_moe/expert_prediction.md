# Expert prediction: prefetch into L3 during GPU attention, in the engine (issue #69, step 4)

Refs #69. Patch: [`strata/expert-prediction/`](strata/expert-prediction/) (`q36_engine.cu` edit and a new header `q36_prefetch.hpp`). Evidence: `strata/expert-prediction/evidence/`.
Earlier offline study (recall of all 8 experts, L3 microbenchmark): [`prediction.md`](prediction.md).
Engine: Strata 0.1.62 (58ee322) plus the combined series, `strata/chat-latency`, `strata/slot-tuning`, and the front-end patch `strata/prefix-reuse/01`, plus this patch.
RTX 3050, node 0 only (`numactl --cpunodebind=0 --membind=0`), `--mtp 1`, `STRATA_Q36_FREE_PACKED=1`, `STRATA_Q36_LAYER_MAJOR=1`, 25 slots per layer with rebalance cap 128 and round robin
(the best setting of `slot_tuning.md`), every run under `bench/managed.py`.

## Verdict

**Prediction pays.** Prefetching the predicted missed experts during the GPU's attention raises whole-model decode from 46.4 to 49.9 tok/s on the fast bench (**+7.6%**, 3 reliable A-B-A pairs,
+7.4 to +7.7%) and from 45.8 to 49.2 tok/s in the 6-turn chat probe (**+7.3%**, 3 reliable pairs, +5.1 to +9.0%). The output is unchanged (greedy text md5 equal, slot hit rate equal at 45.1%).
Cause, measured with the engine's own phase counters: the CPU pool time per layer call falls from 0.500 to 0.423 ms (-15%).
Default off (`STRATA_Q36_PREFETCH=1` turns it on); `serve.sh` is not changed. The `perf` L3 hit counter could not be read (section 4), so the L3 hit change is not measured directly.

## 1. Recall of the misses (step 2, redone for the slot engine)

The earlier study measured recall of all 8 experts. Only the experts that are **not in the GPU slots** cost CPU time, and the slot set is made of the popular experts, so the misses could be harder
to predict. Script: [`bench/predict/miss_recall.py`](bench/predict/miss_recall.py) on the same 14 traces (6,986 decode tokens, layers 1 to 39; `bench/predict/raw/miss_recall.json`, `miss_recall_stdout.txt`).
The slot set of each layer is simulated (25 slots), in three ways: `capped` (counts decayed by 0.98 per token; every 32 tokens at most 3 swaps per layer, which is the engine's cap of 128 swaps per 32 positions
over 40 layers; slot hit rate 47.9%, the engine measures 45.1%), `oracle` (top-25 of the counts so far, refreshed every token) and `static` (top-25 of the whole prompt, in hindsight).
The prefetch set of size K is the top-K of the predictor among the experts without a slot. P1 = the layer's router on its RMS-normed input (no fitting). P2 = the experts of the previous token.
**Miss-set recall** = missed experts found in the prefetch set / missed experts. All 14 prompts, nothing is fitted.

| Slot set (hit rate) | Misses per token per layer | Predictor | K=3 | K=5 | K=8 | K=12 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| capped (47.9%) | 4.17 | **P1 router on layer input** | 55.0% | **75.0%** | 88.3% | 93.7% |
| | | P2 previous token | | 43.9% | | |
| oracle (60.7%) | 3.14 | P1 | 61.5% | 78.4% | 88.6% | 93.3% |
| | | P2 | | 56.0% | | |
| static (58.8%) | 3.30 | P1 | 60.2% | 77.6% | 88.2% | 93.1% |
| | | P2 | | 49.3% | | |

The stop rule of the task (miss recall below about 50%) is passed by a wide margin at K=5 (75%). P1 beats P2 for the misses too. The trace holds the layer input, not the hidden state after attention, and P1 in the engine is
the same attention-free predictor, so the offline numbers are a fair stand-in for it. K=5 is what fits in the attention window (about 10.6 MB at the 35 GB/s read rate, `prediction.md` section 3); with 4.17 misses per layer, K=5 covers 3.1 of them on average.

**In the engine** (counters in `strata/expert-prediction/evidence/engine-counters.txt`, chat probe, 52,080 decode layer calls): 431,262 missed entries, 253,494 on the prefetch list: **58.8%**. This is below the offline 75%.
A likely reason: with `--mtp 1` the engine also runs verify windows of 2 rows, whose misses are the union of two tokens' misses against one list of 5, while offline is one token per row. This was not tested (no `--mtp 0` run).
Chunks (8 KiB) touched before the CPU phase began: 66 to 81% depending on the run, so part of the prefetch is cut short when the CPU phase starts.

## 2. The prototype (step 3)

Design, for each hybrid decode layer (`layer()` in `q36_engine.cu`; rows up to 8, layers with slots, never inside a CUDA graph):

1. At the start of layer N, the layer's input residual `x` is copied (device to device, 8 KB) to a side buffer on the main stream and an event is recorded.
2. A second CUDA stream waits for that event and runs, in parallel with the layer's attention on the main stream: RMS norm with the layer's `post_attention_norm`, the layer's router (`k_gemv_f32`, F32, the same weights the real router uses), and an
   asynchronous copy of the logits to pinned host memory, then records a second event. This is predictor P1. The main stream pays only the 8 KB copy.
3. The host arms a prefetch request. Thread 0 of 6 prefetch threads (pinned to hyperthread siblings of the pool's cores, CPUs 25 to 30) polls the second event, takes the top-5 logits among the experts with no slot (the maximum over the
   rows when a verify window has two), and the six threads claim 8 KiB chunks of those experts' weight blobs in rank order and issue `prefetcht1` for every 64-byte line (or plain loads with `STRATA_Q36_PREFETCH_LOAD`).
4. When the router result reaches the host and the CPU phase starts (`moe_hybrid_cpu`), the host raises an abort flag and the threads stop at the next chunk. The CPU pool then computes the missed experts as before, now partly from L3.
   The prefetch only moves weights, so results are identical.

Screening (one fast decode run per setting, not paired): off 46.2; K=5 with 6 threads 49.8; K=8 49.7; K=8 with 10 threads 49.1; K=5 with plain loads 49.7; K=4 with 3 threads 49.1. The default (K=5, 6 threads, prefetch instructions) was kept.

## 3. Results (paired A-B-A, fresh server per run, node 0)

A = prefetch off, B = `STRATA_Q36_PREFETCH=1`, same binary. Protocols: `fast` = `bench_server.py --runs 1 --no-warmup --decode-only` (cold slots, 256 tokens); `chat` = `bench/serve/slot_session.py` chat mode
(the 6-turn `chat_probe.py`, round 1, tok/s over the 300-token replies). Reliability rules of `bench/paired.py` (baseline drift at most 2%, host gate valid before and after). Reliable pairs:

| Pair | A1 | B | A2 | A drift | B vs mean(A) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast 3 | 46.22 | 49.96 | 46.54 | 0.69% | +7.72% |
| fast 4 | 46.57 | 49.85 | 46.22 | 0.75% | +7.45% |
| fast 10 | 46.31 | 49.88 | 46.36 | 0.11% | +7.65% |
| **fast, mean** | 46.37 | 49.90 | 46.37 | | **+7.61%** |
| chat 21 | 45.51 | 49.03 | 45.53 | 0.04% | +7.71% |
| chat 22 | 46.49 | 49.14 | 47.03 | 1.16% | +5.09% |
| chat 23 | 45.46 | 49.49 | 45.32 | 0.31% | +9.03% |
| **chat, mean** | 45.82 | 49.22 | 45.96 | | **+7.28%** |

Chat round 2 (the same conversation again): B 48.2 to 48.8, A 44.9 to 46.6. The fast bench that `slot_session.py` runs after the chat (slots warmed by the chat): A 47.6 to 49.5, B 51.3 to 51.8.
A one-run check with `bench_greedy.py` (greedy text of 256 tokens, md5 `a804607b874379abdf24756a4e75a0cb` with and without prefetch; 49.5 against 54.5 tok/s, a warm-slot protocol, not paired) shows the same text.

**Why**, from `STRATA_CPU_PHASE=1` (chat probe; the decode sequence is the same in both runs: 519,665 CPU entries, 45.1% slot hits, 14,315 replacements):

| Per CPU layer call (ms) | prefetch off | prefetch on |
| --- | ---: | ---: |
| pool total | 0.4996 | 0.4234 |
| of which gate/up, act quant, down | 0.298, 0.006, 0.195 | 0.235, 0.006, 0.182 |
| route wait | 0.2404 | 0.2046 |
| GPU span after the shared expert to merge done | 0.4357 | 0.3649 |
| CPU pool time over the session | 27.0 s | 23.0 s |

The saving sits in the gate/up matvec, the first read of each expert's weights, as the microbenchmark of `prediction.md` suggested. 0.076 ms per call times about 39 layers is about 3 ms of the 21.6 ms token time at 46.3 tok/s,
which matches the +7.6%. The issue's estimate was 15%: the measured gain is about half, because the engine covers 59% of the misses (the estimate assumed 75 to 82% recall of all experts) and part of the prefetches are cut short.

Unreliable pairs, not used and not logged (reports and run JSON are in the evidence folder): fast 1, 2, 5 to 8 and chat 1 to 5, 10 to 14, 20. Reasons: baseline drift above 2% (fast 1, 2, 8; chat 2, 4, 5, 11, 13, 14, 20),
or the host gate (a foreign sglang or llama-server process on the RTX 3060, or foreign CPU above 1.5 cores). Their B against A differences run from +4.5% to +10.3%, the same range as the reliable ones.

## 4. What is not done

- **L3 hit change not measured:** `perf` is installed but `perf_event_paranoid` is 4 and there is no sudo, so there are no cache counters. The evidence is decode tok/s and the engine's own phase counters.
- **Little tuning:** one setting (K=5, 6 threads, prefetch instructions, CPUs 25 to 30) was screened once against five others. The K-by-threads surface, the pool's workers sharing the hyperthreads, and a look-ahead of two layers
  (predict layer N+1 while layer N's CPU phase runs) were not explored. 66 to 81% of the chunks finish in the window, so a faster prefetch could cover more.
- **Verify windows (`--mtp 1`):** a 2-row window has about twice the misses against one list of 5. A list size that grows with the rows, and a run without `--mtp`, were not tested.
- **Not the serve default:** `serve.sh` is unchanged. Making it the default needs runs of the other recipes (prefill, long contexts, other load on the host).
- **Predictor is attention-free** (the layer input, not the state after attention). A trained pre-gate was not needed under the issue's rule and was not tried.
- **Quality check is thin:** greedy text md5 on one prompt, and identical slot hit counters on the chat probe. The computation is the same code on the same inputs, only the cache state differs.
- Single socket (node 0) by the owner rule. Two sockets were not run.
- Each progress row needs a distinct series because the log refuses repeats, so the series names carry the pair number (`fast p3`, `chat p21`, ...).

## 5. Files

- `strata/expert-prediction/strata-expert-prediction.patch`, `NOTES.md`, `evidence/`
- `bench/predict/miss_recall.py`, `bench/predict/raw/miss_recall.json`, `bench/predict/raw/miss_recall_stdout.txt`
- Progress rows: `bench/history.jsonl` (series `slots25 node 0 fast|chat p<N> prefetch off|on (node 0)`, reliable pairs only), `results.md`
