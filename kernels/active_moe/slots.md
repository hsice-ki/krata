# Expert slots: output quality and slot sweep (issue #94, items 1 and 2)

Refs #94. Engine: the gpu-weights build (Strata 0.1.62 source plus cpu-path, fast-load and gpu-weights patches), `--mtp 1`,
`STRATA_Q36_FREE_PACKED=1`, node 0, RTX 3050, `--pool-workers 11`, `--kv q4_0`, context 4096. Reference = `--expert-vram 0` (0 slots, text
identical to the plain baseline). Every run is under `bench/managed.py`; the sweep pairs are `bench/paired.py` A-B-A, fast protocol (1 run, no warm-up).
Scripts and raw data: `bench/quality/` (see "Files").

## 1. Quality

### 1a. Token agreement (8 prompts, greedy, thinking off, up to 256 tokens)

Prompts: code, prose, list, step-by-step math, short Q and A, summary of a given paragraph, translation, chat (`bench/quality/prompts.json`).
The server returns text, not token ids, so the comparison is on characters and words. "Word match" is `difflib.SequenceMatcher` on the word lists
(2 * matching words / total words; the divergence is skipped over, not counted as the end of the match). It is low when the continuation says
something different in different words, which is not the same as wrong.

First, the control: a second reference run gives the same text for all 8 prompts (determinism: any difference below comes from the placement).

Slots (automatic, 18 of 256 experts per layer) against reference:

| prompt | tokens ref | tokens slots | first differing char | first differing word | word match |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 256 | 247 | 52 | 7 | 0.888 |
| prose | 162 | 141 | 43 | 8 | 0.289 |
| list | 219 | 209 | 41 | 8 | 0.380 |
| math | 256 | 256 | identical | identical | 1.000 |
| qa | 71 | 77 | 274 | 43 | 0.746 |
| summary | 73 | 73 | 355 | 60 | 0.952 |
| translation | 39 | 39 | identical | identical | 1.000 |
| chat | 256 | 256 | 573 | 92 | 0.886 |

Five resident layers (`STRATA_Q36_GPU_EXPERT_LAYERS=5`) against reference: identical on translation only; first differing word 7 (code), 113 (prose),
1 (list), 52 (math), 43 (qa), 24 (summary), 58 (chat); word match 0.974, 0.952, 0.416, 0.795, 0.746, 0.938, 0.374 (full table in
`bench/quality/evidence/quality/compare.md`).

I read the pairs. Both sides are coherent and correct in every prompt:

- Prose: two different, equally good lighthouse paragraphs (the divergence is at the 8th word: "the first heavy drops" against "the horizon swallowed"). The low word match is
  a different story, not a worse one.
- List: both give ten sensible gardening tips; slots swapped the order and two tips ("annually", "companion planting" in place of "choose varieties").
- Code: both are the same correct iterative `fibonacci` with the same loop. Slots wrote a shorter docstring (no doctest block) and ended with `print(fibonacci(0))`, `print(fibonacci(10))`. The reference was cut at 256 tokens inside the `print(f` line.
- Q and A (seasons), summary, chat: same content, one different clause or word ("is delayed" against "falls behind schedule"); the summary keeps all five facts in both. The 5-layer text has the same kind of changes.
- Math: the slots text is identical to the reference. Both are cut at 256 tokens before the final time, so the final answer was not compared (the steps shown are right).
- No repetition loops, no broken formatting, no wrong facts found in either variant.

The first difference is a near-tie early in the answer (word 7 or 8 in three prompts), after which the two continuations drift apart. That is the expected greedy behaviour for a
small numeric change (the GPU path computes slot experts with q8_1 MMVQ, the CPU pool with its own kernels), not a sign of damage.

### 1b. Accuracy (40 short questions, greedy, 32 tokens, graded by string match)

`bench/quality/questions.json`: 10 arithmetic, 8 unit conversions, 8 capitals, 7 code outputs, 7 dates and calendar facts (the exact answers are in the file). Each question
ends with "Answer with only the final answer, no explanation.". A question is correct when an expected string occurs in the answer (lower case, thousands commas removed,
not inside a longer number).

| variant | correct of 40 |
| --- | ---: |
| reference (`--expert-vram 0`) | 40 |
| reference, second run | 40 |
| slots (automatic, 18 per layer) | 40 |
| 5 resident layers | 40 |

All three give the same answer text for all 40 questions (0 of 40 differ). So there is no measured difference, but the set is too easy to see a small one: the model is at the ceiling,
and 40 questions cannot show a drop smaller than about 5 to 7 points (one binomial standard error at 90% accuracy with n = 40 is 4.7 points; one question is 2.5 points). A difference of 1 or 2 questions (2.5
or 5 points) would be inside the noise of this set and should not be read as a quality change either way. Honest limit: this result says "no large accuracy loss on easy facts", nothing finer.

### 1c. Log-probabilities: not available

The q36 engine does not return `logprobs`: a request with `"logprobs": true, "top_logprobs": 3` is answered without the field
(`bench/quality/evidence/logprobs_probe.py`; in the Strata source the `LP` lines come from `program/generate.cpp`, not from the q36 engine), and the server has no `echo`. So there is no mean log-probability of the
reference continuation and no perplexity, and no measured prefill-versus-decode split. The argument from the code is: a scoring pass over a text would run as a prompt, and a prompt
chunk of more than 128 rows streams every layer's experts into the staging buffers (MMQ on the GPU), so slots never take part in it. Only a token-by-token decode (and the MTP verify rows) uses the slot numerics, which is why the
quality check above is made through generation. A real perplexity check needs an engine change (return logprobs from the decode path) and is left open.

## 2. Slot sweep

`--expert-vram X` is the whole hybrid budget, and the engine takes the two staging buffers (1.10 GiB) out of it first (`place_experts`): X = 2.42 gives the automatic 18 slots (1.32 GiB). Larger X is clamped to the VRAM
that is free (free less staging less 512 MiB), so the most that fits is 24 slots per layer (X = 2.9, 1.76 GiB, 241 MiB free). One slot per layer on all 41 layers (40 main layers and the MTP block) costs 75 MiB.
Each row is one paired A-B-A (A = reference), decode-only, 1 run, no warm-up, all host gates valid, drift of A below 0.4%; prefill is a single separate run of the 2,400-token prompt.

| `--expert-vram` | slots per layer | VRAM free after load (MiB) | decode A (tok/s) | decode B (tok/s) | B vs A | hit rate (decode) | replacements per token | prefill (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (reference) | 0 | not measured | 33.2 | 33.2 | 0 | 0% | 0 | 145.7 (earlier pair, same build) |
| 1.7 | 8 | 1405 | 33.19 | 38.96 | +17.4% | 26.4% | 0.25 | 144.8 |
| 2.1 | 13 | 1069 | 33.16 | 41.28 | +24.5% | 33.2% | 0.25 | 144.5 |
| 2.42 (= automatic) | 18 | 659 | 33.17 | 43.26 | +30.4% | 38.7% | 0.25 | 143.8 |
| 3.2 (clamped) | 21 | 411 | 33.20 | 44.68 | +34.6% | 41.6% | 0.25 | 143.4 |
| 2.8 | 23 | 323 | 33.09 | 45.48 | +37.4% | 44.0% | 0.25 | 143.2 |
| 2.9 | 24 | 241 | 33.26 | 45.42 | +36.6% | 44.4% | 0.25 | 143.4 |

(The automatic setting without the flag gave the same placement and 43.21, +30.3%. A pair at X = 4.0 gave the same 21 slots as 3.2 but was UNRELIABLE (drift 3.4%) and is not used; the first
pair at X = 2.8 was unreliable too and was rerun.)

How to read the log: the engine prints, when it exits cleanly (the script stops the front end with SIGINT so the engine gets STOP and QUIT), one line
`hybrid experts: G of N batch entries on the GPU (P%), C on the CPU pool in T ms, R slot replacements`. An entry is one (token, layer, routed expert) pair; G were found in a VRAM slot and ran on the GPU, C ran on the CPU pool, R is the number of
slot contents replaced. The counters start at the end of warm-up and are cumulative, so the table subtracts a second start that only sends the 56-token prompt (the prompt's share, which includes
filling the slots after the prompt) and divides by the 256 decoded tokens. Hit rate = G / N of the decode part.

Findings:

- Decode grows with the slot count and flattens: +17% at 8 slots, +30% at 18, +37% at 23 to 24. Each added slot per layer gives about 1.2 percentage points of hit rate. 18 to 24 slots (0.44 GiB more) buys +5% decode.
- Replacements per token are 0.25 at every point: the policy is at its cap (8 replacements per 32 positions), so the hit rate is still rising during a 256-token decode, and the slots are far from tuned to the text.
- The numbers above start from cold slots (the experts 0 to S-1, then the prompt's counts). With the decode prompt sent once before the timed run (`--warmup`, paired, same session) the automatic setting reaches 51.08 tok/s against 32.96 to 33.25 for the reference
  (+54.3%, `evidence/sweep/autowarm`). The +52.5% in `vram.md` section 6 was measured with the greedy request in front of the timed one, so it is this warmed-slot figure for one repeated prompt, not the cold-start gain
  for a new prompt (+30% here). Both are real; which one users see depends on how similar consecutive requests are.
- Prefill changes by -1.7% at most (145.7 to 143.2 at 23 slots). The prompt streams the experts, so slots do not help it; I did not find out why it loses a little.

### Replacement policy (`q36_engine.cu`, `Hy`, `rebalance`, `after_rows`)

1. Each layer has S slots. At load, slot s holds expert s. A per-layer score counts how often the router chose each expert: prompt chunks add their routing counts, decode and verify rows add 1 per chosen expert once the rows are kept (rejected drafts do not count).
2. `rebalance(max_swaps)` ranks the layer's experts by score. Any expert in the top S that has no slot takes the slot of the lowest-scored resident expert, if that resident scores lower (frequency, not recency: it is a decayed count, not LRU). The new blob is copied from the pinned host copy over PCIe.
3. After a prompt it runs with up to 2,048 replacements over all layers (enough to refill every slot once). During decode it runs at every position that is a multiple of 32 (`kRebalanceEvery`), with at most 8 replacements over all layers in that call.
4. Layers are visited from 0 upward until the 8 are used, and the scores of a layer are halved only when it is visited, so late layers are served only when early ones need no change and keep unhalved counts. After 32 positions only up to 8 of the 41 layers' slots can change.
5. `STRATA_Q36_FIXED_SLOTS=1` turns it off. There is no use of a routing predictor: the policy reacts to past counts only, so a predictor (#69) could feed the scores, and the cap of 8 per 32 positions is the first limit to relax (it binds at all points above).

## 3. Recommendation

- Setting: keep the automatic `--expert-vram` (18 slots, 659 MiB free, +30% cold, up to +54% when requests repeat) as the default. The best measured fixed point is `--expert-vram 2.8` (23 slots, +37.4%, 323 MiB free), but 18 to 23 slots is only +5% more decode and
  costs 336 MiB of margin. 24 slots (X = 2.9) leaves 241 MiB and buys nothing over 23. The VRAM margin matters for longer contexts and for the layer-major prefill buffers (#84), which I did not test with slots here.
- Quality: the results support slots on by default for decode. Eight different prompts stay coherent and correct, the control run is deterministic, and the 40 questions are 40/40 with identical answers in all variants. The caveats are real: the text is not identical to the plain baseline (first difference
  at word 7 to 8 in three of eight prompts), the question set is at its ceiling and cannot resolve small losses, and there is no log-probability or perplexity measurement because the engine does not return logprobs. If the owner needs a bit-exact default, `--expert-vram 0` with `STRATA_Q36_FREE_PACKED=1` gives the baseline text (+2.2% decode).
- Next, by expected gain: raise the decode rebalance cap (8 per 32 positions saturates at every point) and drive the scores from a predictor (#69); items 3 and 4 of #94 (free group A, allocation rounding) for more slots, each 75 MiB being worth about 1.2 points of hit rate.

## Files

- `bench/quality/prompts.json`, `questions.json`: the 8 prompts and the 40 questions with their expected answers.
- `bench/quality/run_quality.py URL OUT.json`: runs both sets against a server. `compare.py REF.json OTHER.json ...`: the tables above.
- `bench/quality/slot_point.py`, `sweep_point.sh`, `sweep_table.py`: the sweep (paired decode, prompt-only counters, prefill), run from `kernels/active_moe` on the host; `sweep_point.sh LABEL "<args>"`.
- `bench/quality/evidence/`: `quality/` (the four run JSONs and `compare.md`), `sweep/<point>/` (pair report, bench JSONs with the counters, placement line), `sweep/table.md`, `logprobs_probe.py`.
- Progress rows: `bench/history.jsonl` and `results.md` (series "slots ... (node 0)"; unreliable pairs are not logged).
