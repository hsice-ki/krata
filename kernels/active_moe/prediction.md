# Expert prediction for the CPU expert phase (issue #69, steps 1 to 3, with a step 4 estimate)

Question: can the experts a token will use be predicted early enough to prefetch them into L3 while the GPU runs
the layer's attention (about 0.3 ms per CPU layer)? The prefetch must help the CPU expert matvec. Output stays exact:
the prefetch only moves weights, it does not change any computation.

Host: RTX 3050 (GPU 0) on PCIe 3.0 x8, Xeon E5-2650 v4, **one socket only** (NUMA node 0: CPUs 0 to 11 and 24 to 35,
31.8 GB, 30 MB L3). Owner rule: no dual-socket placement or work. All numbers here are single socket.

## Summary

- **Predictor 1 (the layer's own router on the layer input, no training) is good enough.** Recall@8 is 82% on held-out
  prompts (layers 1 to 39, mean; 64% to 89% per layer). Recall@5 is 59%, recall@12 93%, recall@16 96%. Training a
  linear pre-gate is not needed (issue rule: only if predictor 1 is under 50%).
- **The prefetch window holds about 5 experts, not 8.** Reading into L3 runs at about 35 GB/s on one socket, so 0.3 ms
  fits 10.6 MB, which is 5 whole experts (1.9 MB each) in 182 of 200 trials, and never 6.
- **Matvec with prefetched experts (measured):** 0.552 ms with no prefetch, 0.412 ms with about 4.7 of 8 experts in
  L3 (the expected hit count at recall@5), 0.346 ms with all 8 in L3. Saving: about 0.14 ms per CPU layer.
- **Step 4 estimate (marked as estimate):** 3.3 ms per token if the saving scales to the Strata pool time measured
  earlier (12.6% of 26.1 ms), or 5.5 ms per token from the microbenchmark alone (21%). Both are above the 10% threshold.
  Step 4 is worth prototyping, with the caveats in section 5.

## 1. Traces (step 1)

Capture: [`bench/predict/capture_hidden.cpp`](bench/predict/capture_hidden.cpp), a superset of
[`bench/profile/route_capture.cpp`](bench/profile/route_capture.cpp) (that file is unchanged). It is built as
`llama-eval-callback` from llama.cpp 9d25e0014 (CPU only). It logs, for every generated token and every layer 0 to 39,
the router logits (256, before softmax), the top-8 ids and the layer input hidden state (2048 fp32). Records are 9,256
bytes. Driver: [`bench/predict/run_capture.sh`](bench/predict/run_capture.sh). Prompts:
[`bench/predict/prompts/make.py`](bench/predict/prompts/make.py) (ChatML, thinking off, greedy, up to 576 tokens).

Run settings: `numactl --cpunodebind=0 --membind=0`, `-t 12`, `nice -n 19`, one prompt per GPU 0 lock hold
(`flock -w 900`; each prompt run took 1.5 to 7 minutes).

| Split | Prompts (decode tokens) |
| --- | --- |
| train (3,498 tokens) | c1 code (576), r1 story (576), ch1 chat (352), l1 list (266), q1 reasoning (576), c3 code (576), r3 essay (576) |
| test (3,488 tokens) | c2 code (576), r2 essay (521), ch2 chat (181), l2 table (558), q2 logic (500), l3 checklist (576), q3 puzzle (576) |

Total: **6,986 decode tokens over 14 prompts** (code, prose, chat, lists, reasoning), 6,986 x 39 layer records. The
ten prompts of the first pass gave 4,682 tokens: chat and list answers end early. Four longer prompts (c3, r3, l3, q3)
were added to pass 5,000. Split is by prompt. Traces are not in git: about 2.1 GB at
`~/krata-work/expert-prediction/traces/main/` on the GPU host. Text of every generation and the capture logs are in
[`bench/predict/raw/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/predict/raw).

Checks: the captured top-8 ids equal the top-8 of the captured logits in 2,179,626 of 2,179,632 rows (the other six are
ties). Layer 0 is not recorded (its input is the embedding, which the eval callback did not expose), so all predictor
numbers cover layers 1 to 39.

## 2. Recall and precision (step 2)

Analysis: [`bench/predict/recall.py`](bench/predict/recall.py). Output: [`bench/predict/raw/recall_summary.json`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/bench/predict/raw/recall_summary.json)
(per layer and per K).

Predictors for layer L, token t (predicting the 8 experts that layer L will select):

- **P1: router of layer L on the normed layer input.** The layer input is the residual stream before attention of
  layer L. It is RMS-normed with `blk.L.post_attention_norm.weight`, then multiplied by the layer's router
  (`blk.L.ffn_gate_inp.weight`, F32). No fitting.
- **P1raw:** same router on the raw input without the norm (ablation, shows the norm matters).
- **P2: temporal.** Top-K of the layer's router logits at token t-1.
- **P3: union.** Top-K of P1 plus the 8 experts of token t-1 (the prefetch set if both are used).
- **P4: ridge pre-gate** (linear, fitted on the train prompts). Not needed by the issue rule (P1 is above 50%). It was
  computed for reference only and is worse than P1 at every K.

Recall@K = (selected experts found in the K predictions) / 8, mean over tokens. Precision@K = hits / K.
Bytes = predicted experts x expert size of that layer (gate + up + down, 1.9 MB on average), per token per layer.

**Test split (held-out prompts), mean over layers 1 to 39:**

| Predictor | K | Recall (%) | Layer range (%) | Precision (%) | Bytes per layer (MB) |
| --- | ---: | ---: | --- | ---: | ---: |
| **P1 router on normed input** | 5 | **58.5** | 48 to 62 | 93.6 | 9.6 |
| | 8 | **82.3** | 64 to 89 | 82.3 | 15.3 |
| | 12 | **92.5** | 75 to 98 | 61.6 | 23.0 |
| | 16 | **95.6** | 81 to 99 | 47.8 | 30.7 |
| P1raw (no norm) | 5 / 8 / 12 / 16 | 54.4 / 73.8 / 84.6 / 89.2 | | 87.1 / 73.8 / 56.4 / 44.6 | 9.6 / 15.3 / 23.0 / 30.7 |
| P2 temporal | 5 / 8 / 12 / 16 | 28.4 / 38.8 / 47.2 / 52.3 | | 45.5 / 38.8 / 31.5 / 26.2 | 9.6 / 15.3 / 23.0 / 30.7 |
| P3 union (P1 top-K + prev 8) | 5 | 71.2 | | 52.7 | 20.9 |
| | 8 | 87.0 | | 53.5 | 25.1 |
| | 12 | 94.3 | | 46.1 | 31.6 |
| | 16 | 96.6 | | 38.7 | 38.5 |
| P4 ridge pre-gate (reference) | 5 / 8 / 12 / 16 | 26.6 / 34.6 / 41.3 / 46.1 | | 42.5 / 34.6 / 27.5 / 23.0 | 9.6 / 15.3 / 23.0 / 30.7 |

Train split (same predictors): P1 recall 58.5 / 82.4 / 92.4 / 95.4 at K = 5 / 8 / 12 / 16. P1 has no fitted
parameters, so train and test differ by under 1 point. P2 train: 29.5 / 40.1 / 48.3 / 53.3.

Per layer, P1 at K=8 (test) runs from 64% to 89%, with the lowest values in the first layers (layer 1: 68%, layer 2:
64%). The per-layer lists are in `recall_summary.json`.

**Precision cost.** At K=8 P1 prefetches 15.3 MB per layer per token and 18% of that (2.8 MB) is wasted. At K=5 the
waste is 6%. The union P3 at K=8 costs 25 MB per layer for 87% recall. P1 at K=12 costs 23 MB for 92.5%, so the plain top-K of P1
is the better choice.

## 3. L3 prefetch microbenchmark (step 3)

Code: [`bench/predict/l3_prefetch.cpp`](bench/predict/l3_prefetch.cpp). Raw: [`bench/predict/raw/l3/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/predict/raw/l3).

Setup, deviating from the issue text where the single-socket rule requires it:

- Experts on NUMA node 0 only, 12 worker threads on node 0's physical cores. The issue asked for half the pages per
  node (both sockets). The single-socket rule replaces that. The two-socket numbers in the earlier profile are
  not used here.
- One expert = gate (512 x 2048, Q4_K), up (512 x 2048, Q4_K), down (2048 x 512, Q5_K): 1,900,544 bytes, the real mix.
- The MoE FFN of 8 experts: gate and up matvec (ggml CPU AVX2 vec_dot, Q8_K input), SiLU, Q8_K quantization, down matvec.
- Per trial: 192 MB buffer read to flush L3, then prefetch h experts by reading them into L3 (12 threads), then the
  8-expert matvec. 200 trials per h, 16 expert sets. Medians reported.
- Window test: prefetch of all 8 experts in order with a 0.3 ms deadline (200 trials).
- Two full runs in the same session (run6 and run7); their medians agree within 1.5%.

| h (prefetched experts) | Matvec ms, run6 | Matvec ms, run7 | Prefetch of h experts to completion, ms | Prefetched MB |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.551 | 0.553 | 0 | 0 |
| 1 | 0.527 | 0.530 | 0.058 | 1.9 |
| 2 | 0.494 | 0.500 | 0.114 | 3.8 |
| 3 | 0.463 | 0.469 | 0.171 | 5.7 |
| 4 | 0.432 | 0.437 | 0.228 | 7.6 |
| 5 | 0.400 | 0.404 | 0.284 | 9.5 |
| 6 | 0.370 | 0.375 | 0.341 | 11.4 |
| 7 | 0.348 | 0.352 | 0.398 | 13.3 |
| 8 | 0.346 | 0.348 | 0.455 | 15.2 |

Reading: the matvec falls by about 0.03 ms per prefetched expert up to 5, then flattens near 0.35 ms (the matvec then
costs about 0.35 ms even fully in L3, so it is partly compute bound).

**Fit in the 0.3 ms window (run6 / run7):** 10.6 MB read in 0.314 ms (median), which is 5 whole experts (median 5, min
3 and 4). Five whole experts finished in 182 of 200 trials (run6) and 178 of 200 (run7). Six never finished. The
prefetch rate is about 34 GB/s, the single-node read ceiling in `profile.md`.

## 4. Combined estimate (step 4, estimate, not measured end to end)

Model: each CPU layer's prefetch set is P1 top-5 (the window limit). The expected hits are 8 x recall@5 = 8 x 0.585 =
4.7. The matvec time at 4.7 hits is linearly interpolated from the h table (run6, run7 average): 0.412 ms. Without
prefetch: 0.552 ms. Saving per layer: about 0.14 ms, about 25% of the matvec.

Per token, 39 layers (layer 0 has no predictor):

- **Microbenchmark, absolute:** 39 x 0.140 = **5.5 ms per token**.
- **Scaled to the Strata pool:** the pool takes 0.330 ms per CPU layer in the last two-socket measurement
  ([`cpu_path.md`](cpu_path.md)). A 25% cut of that is 0.084 ms per layer, so 39 x 0.084 = **3.3 ms per token**.
- **Decode base for the percentage:** 38.30 tok/s = 26.1 ms per token (the last measured patched two-socket build,
  [`cpu_path.md`](cpu_path.md) section 3). A single-socket base was not measured here.
- **Result:** 3.3 ms is 12.6% and 5.5 ms is 21% of 26.1 ms. Both are above the 10% threshold. A single-socket base is
  probably slower, which would lower the percentages.

Other cost not included: the prefetch threads run during the GPU attention window (CPU is otherwise idle then), so no
extra time if the prefetch stays inside 0.3 ms. The matvec sync cost (about 0.001 ms per layer) is unchanged.

**Is step 4 worth it?** Yes, on these numbers, with a clear caveat: the gain rests on a predictor that was not run with
its exact input. P1 uses the layer input with the post-attention norm, but the router really sees the hidden state
after attention. Our stand-in differs from the captured router logits by 8% in mean absolute error (cosine 0.9993), and
the attention term is not captured, so the true recall of an attention-free predictor is not measured. The step 4
prototype should first measure P1 recall at K=5 with the router's real input inside the engine, since that input is the
one thing this study could not capture.

## 5. Limits

- Single host, single model file, single socket. Recall is on 14 prompts in five categories; decode routes from other
  prompt types could differ.
- The router input is approximated (section 4). Layer 0 is not covered.
- Greedy decode with thinking off, CPU-only llama.cpp (tool, not benchmark). The hidden states are llama.cpp's fp32
  residual stream, not Strata's; the routes match Strata's model file but not necessarily its numerics.
- The microbenchmark has no GPU work running in parallel and the L3 is flushed by a 192 MB read before each trial.
  In decode, the GPU's memory traffic and the other workers' load may change the prefetch rate.
- Strata's pool time (0.330 ms) was measured with two sockets; the 25% scaling is a rough transfer.
- Earlier microbenchmark (`bench/profile/cpu_matvec.cpp`, used in `profile.md`): it never calls `ggml_cpu_init()`, and
  its input is quantized with the Q4_K traits (`from_float`), so the dot products returned 0 in my check (see
  `l3_prefetch.cpp`, which calls both). Its timings were not re-measured here, so they are unchanged but unverified.
- The lock wait during capture was long (other workers' runs). Capture timings are not benchmarks.
- No progress-log row: no engine number changed in this task. Step 4 would add rows if it is built.

## 6. Files

- Capture: `bench/predict/capture_hidden.cpp`, `bench/predict/run_capture.sh`, `bench/predict/prompts/` (`make.py`, 14 prompts)
- Recall: `bench/predict/recall.py` (`raw/recall_summary.json`, `raw/recall_stdout.txt`)
- Microbenchmark: `bench/predict/l3_prefetch.cpp` (`raw/l3/` runs and drift logs)
- Text of each generation and capture logs: `bench/predict/raw/traces_text/`, `raw/capture_logs/`
- Traces (not in git): `~/krata-work/expert-prediction/traces/main/` on the GPU host
