# Expert slot tuning: rebalance cap and slot count (issues #99 and #94)

Refs #94 #99. Patch: [`strata/slot-tuning/`](strata/slot-tuning/) (one file, `q36_engine.cu`). Raw data: `strata/slot-tuning/evidence/`.
Engine: Strata 0.1.62 (58ee322) plus the combined series, `strata/chat-latency` and the front-end patch `strata/prefix-reuse/01`, plus this patch.
Always `--mtp 1`, `STRATA_Q36_FREE_PACKED=1`, `STRATA_Q36_LAYER_MAJOR=1`, RTX 3050, node 0, context 4096, every run under `bench/managed.py`.

## Result

| | stock policy, 21 slots | cap 128 + round robin, 21 slots | cap 128 + round robin, 25 slots |
| --- | ---: | ---: | ---: |
| chat probe, 6 turns, round 1 (tok/s, 300-token replies) | 39.5 | 45.0 (+11.7 to +13.8%) | 45.4 (+14.4 to +15.2%) |
| chat probe, round 2 | 40.6 | 44.3 | 45.0 |
| new topic after a 512-token essay (code request, cold server) | 33.1 | 39.7 | not run |
| cold bench decode (`bench_server.py`, fast protocol) | 45.0 | 46.0 (+2.2%) | not run |
| warm bench decode (`bench_greedy.py`, the "50.3" protocol) | 50.3 | not run | 50.7, 52.1 (+0.8%, +4.5%) |

Best setting: `STRATA_Q36_REBAL_SWAPS=128 STRATA_Q36_REBAL_RR=1 --expert-vram 4.0 --expert-slots 25`. Chat decode goes from 39.5 to 45.4 tok/s (+14.9% mean of 3 reliable paired runs). The same-prompt
warm bench barely moves (+0.8% and +4.5%): that bench measures slots that already adapted to its own prompt, which is why it showed 50.3 while a real chat showed 34 to 41.
The gain is the speed at which slots follow a new topic. Output stays coherent (below). `serve.sh` now uses these as defaults.

## 1. What the policy did (#99)

Read from the code (`rebalance`, `after_rows`, `q36_engine.cu`): at every 32nd decode position `rebalance(8)` replaces at most 8 slot contents over **all layers**, walking the layers
from layer 0 upward and stopping when the 8 are used. Two consequences, the second not in the issue:

1. The cap of 8 per 32 positions binds at every slot count (0.25 replacements per token).
2. **Late layers are starved.** The walk always starts at layer 0, so layers near the front use the 8 swaps, and layers behind them are never visited while the early ones still want changes
   (the scores of a layer are only halved when it is visited either). Round robin (start each decode call at the layer after the last one served) fixes this and is worth as much as a 4x higher cap.

Patch switches (all default to the old behaviour):

| Variable | Default | Meaning |
| --- | ---: | --- |
| `STRATA_Q36_REBAL_SWAPS` | 8 | replacements per rebalance over all layers (decode and verify rows) |
| `STRATA_Q36_REBAL_EVERY` | 32 | positions between rebalances |
| `STRATA_Q36_REBAL_RR` | off | start each decode rebalance at the layer after the last one served (the prompt's big rebalance keeps starting at 0) |

### Sweep (chat_probe, 21 slots, one engine start per row, fresh server, deterministic: the repeated rows gave the same numbers)

"Chat r1 / r2" is tokens per second over the 300-token replies of round 1 and round 2 (turns 2, 3, 4, 6; the haiku turn is 20 tokens and left out). "Decode after chat" is
the fast-protocol decode prompt sent after the chat (a different topic: the slots must re-adapt). Hit rate and replacements are the engine's counters over the whole session
(prompts included).

| Setting | Chat r1 | Chat r2 | Decode after chat | Hit rate | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock (cap 8) | 39.3, 39.5 | 40.6, 40.8 | 38.4, 38.7 | 22.2% | 5,473 |
| cap 32 | 40.4 | 40.0 | 39.3 | 23.7% | 7,352 |
| cap 128 | 41.3 | 40.9 | 41.3 | 33.2% | 14,426 |
| cap 512 | 44.3 | 43.7 | 44.4 | 47.0% | 21,891 |
| cap 2048 (no cap) | 45.1 | 43.6 | 44.5 | 47.0% | 21,891 |
| round robin, cap 8 | 40.7 | 40.5 | 40.9 | 23.8% | 5,596 |
| round robin, cap 16 | 41.6 | 42.9 | 41.4 | 25.5% | 6,012 |
| round robin, cap 32 | 43.9 | 43.2 | 41.9 | 30.4% | 6,952 |
| round robin, cap 64 | 44.1 | 43.1 | 42.6 | 36.0% | 8,398 |
| **round robin, cap 128** | **45.2** | 44.3 | **45.8** | 40.6% | 11,452 |
| round robin, cap 256 | 43.7 | 43.9 | 44.4 | 45.3% | 22,030 |
| round robin, cap 512 | 44.6 | 45.0 | 45.6 | 47.0% | 21,891 |
| round robin, cap 64 every 16 positions | 45.1 | 43.9 | 44.5 | 42.7% | 14,337 |

Reading: without round robin the cap has to reach 512 before the late layers get slots (47% hit rate, 21,891 replacements, the number that fills every slot once for this text).
With round robin 128 gets the same speed with half the replacements. A higher hit rate beyond that costs more copies than it saves: cap 256 and 512 reach 45 to 47% hit rate
but are not faster than 128 (each replacement is one expert copy over PCIe, about 0.3 ms, and the swaps stall the decode stream). Rebalancing every 16 positions instead of 32 gives nothing more.
Cap 128 with round robin is the recommended setting.

### Warm-up and topics (cold server, 512 tokens per request, tok/s per 64-token window in the JSON)

Prompt A: essay on Rome. Prompt B: Python program (scraper, SQLite, tests). Order A, B, A on one server. Tokens per second over the whole request.
(`1,024` tokens per request gave the same picture: A 42.7 / B 33.1 / A 43.1 stock, A 45.9 / B 39.2 / A 45.5 with cap 128 + round robin.)

| Policy | A cold | B (new topic) | A again | Hit rate (session) | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| `STRATA_Q36_FIXED_SLOTS=1` (lower bound, 1,024 tokens) | 36.4 | 33.1 | 37.8 | 9.4% | 0 |
| stock | 43.4 | 33.1 | 42.9 | 28.9% | 2,191 |
| cap 128 + round robin | 46.4 | 39.7 | 45.4 | 49.3% | 7,609 |
| cap 512 + round robin | 44.9 | 40.3 | 45.5 | 51.5% | 12,867 |
| cap 2048 | 45.1 | 39.1 | 44.4 | 51.5% | 12,867 |

- Warm-up is fast with a working policy: the first 64-token window of A is already at the plateau (45 to 49 tok/s); it does not climb over the 512 or 1,024 tokens. Under the stock policy A also starts
  high (the first slots hold experts 0 to S-1 and the prompt's counts refill them after the prompt), but B, a new topic, gets **no gain at all**: 33.1 tok/s is the same as the fixed-slot run (33.1). The stock cap is too slow to
  re-adapt to code after prose in 1,024 tokens (hit rate over the session 28%).
- A new topic costs speed with every policy (B is 6 to 7 tok/s below A with cap 128: code routes to other experts than prose), and the slots return to A's speed after it (A again 45.4).
  The new topic is re-adapted inside the first 100 or so tokens of B with cap 128 (the windows of B are 37 to 42 tok/s throughout, no ramp).
- Not done: 4,096-token generations (the context is 4,096 and a 3,000-token reply would end the probe); the predictor-driven scores of #99 item 4 (needs the #69 router-on-input predictor inside the engine).

## 2. Slot count and VRAM (#94)

`--expert-vram X` is the budget including the 1.10 GiB staging buffers. The engine clamps it to the free VRAM (21 slots, 410 MiB free). `--expert-slots N` bypasses the clamp and the engine only checks
that the allocations fit. **25 slots per layer (1.83 GiB) is the maximum that loads**: 28 and 31 are refused with "not enough VRAM left ... 3484 MiB needed, 3277 MiB free". Chat probe, cap 128 + round robin:

| Setting | Slots per layer | VRAM free after load (MiB) | Chat r1 | Chat r2 | Decode after chat | Hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--expert-vram 2.0` | 12 | 1,150 | 42.3 | 42.1 | 41.2 | 34.7% |
| `--expert-vram 2.5` | 19 | 576 | 44.8 | 43.8 | 44.2 | 40.8% |
| `--expert-vram 3.0` | 21 | 410 | 45.2 | 44.4 | 45.8 | 40.6% |
| `--expert-vram 3.25` | 21 | 410 | 46.6 | 45.9 | 47.4 | 40.6% |
| `--expert-vram 4.0` (clamped) | 21 | 410 | 46.6 | 45.4 | 45.9 | 40.7% |
| `--expert-slots 23` | 23 | 322 | 45.0 | 43.5 | 44.9 | 41.4% |
| `--expert-slots 25` | 25 | 158 | 45.7 | 46.4 | 49.2 | 45.1% |

The 3.25 row has the same placement, hit rate and replacements as 3.0 (21 slots, 11,452 replacements) and is 3% faster; I do not know why (the 3.0 row repeated exactly). Treat differences of 3% between
single sessions as session offset. The paired A-B-A runs below are the evidence.

- Each slot per layer adds 75 MiB and about 1 to 1.5 points of hit rate; 21 to 25 slots gives +1.5 to +3% chat decode and +6% on the decode-after-chat prompt.
- **Layer-major prompts still work at 25 slots**, with 158 MiB free: 1,093, 2,155, 3,235 (also at 23 slots) and 3,759 tokens (25 slots) all ran the layer-major path, first token 3.5 to 4.4 s, no fallback line
  (`strata/slot-tuning/evidence/ft25.txt`, `ft23.txt`, `ft25long.txt`). The chat probe's turns 5 and 6 (prompt 800 to 860 tokens) ran with it. I did not test concurrent sessions or images with 25 slots.
- Resident layers (`STRATA_Q36_GPU_EXPERT_LAYERS`) are not worth combining: a resident layer costs 0.46 GiB (6 slots on every layer) and earlier measurements gave 2 ms per GiB for resident layers against about 8 for
  slots; the one staging buffer it would allow (saves 0.55 GiB) slows the prompt stream. Not measured here.
- Group A (GGUF-layout Q8_0 copies) conflicts with layer-major (#84) and the 498 MiB rounding and 82 MiB router copy were not touched (#94 items 3 and 4 stay open).

## 3. Paired A-B-A (chat metric, repeatability)

`bench/paired.py` with `bench/serve/slot_session.py` as the bench script: A = stock policy, 21 slots, B = the variant, same binary, each of the 3 runs is one engine start with the whole 6-turn probe (2 rounds) and the
decode bench. Metric: round-1 tok/s over the 300-token replies. Reliable = drift of A below 2% and the host gate valid. Unreliable pairs are listed, not used.

| Pair | B | A1 | B | A2 | B vs mean(A) | Drift | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| c21-1 | 128 + rr, 21 slots | 39.54 | 44.97 | 39.47 | +13.83% | 0.18% | reliable |
| c21-2 | 128 + rr, 21 slots | 40.34 | 45.10 | 40.44 | +11.66% | 0.25% | reliable |
| c21-3 | 128 + rr, 21 slots | 41.00 | 45.13 | 39.54 | +12.07% | 3.56% | UNRELIABLE |
| c21-4 | 128 + rr, 21 slots | 39.47 | 45.18 | 41.01 | +12.28% | 3.90% | UNRELIABLE |
| c25-1 | 128 + rr, 25 slots | 40.82 | 46.06 | 39.33 | +14.93% | 3.65% | UNRELIABLE |
| c25-2 | 128 + rr, 25 slots | 39.43 | 45.34 | 39.26 | +15.24% | 0.43% | reliable |
| c25-3 | 128 + rr, 25 slots | 39.43 | 45.37 | 39.86 | +14.44% | 1.09% | reliable |
| c25-4 | 128 + rr, 25 slots | 39.43 | 45.40 | 39.76 | +14.66% | 0.84% | reliable |

The 21-slot variant has only 2 reliable pairs (the other two failed on a slow A run, B was 45.1 in all four); the 25-slot variant has 3 reliable pairs, which is what the `serve.sh` change needs.
B is the same to 0.3 tok/s in all eight runs. The A runs drift (39.3 to 41.0) because stock-policy slots depend on timing of the replacements.
The warm bench (`bench_greedy.py`: a greedy request first, then the timed decode), 25 slots against stock 21: -0.65% (unreliable, A drift 3.4%), +0.81%, +4.53%.
Cold fast-protocol bench (`bench_server.py`), 21 slots: +2.17% (reliable); with cap 512 + round robin -0.8% (A 44.91, 45.10, B 44.74; the swaps cost more than they save in a 256-token decode).

## 4. Quality (coherence only, 40-question set, `bench/quality/questions.json`)

| Setting | Correct of 40 | Answers differing from stock |
| --- | ---: | ---: |
| stock, 21 slots | 40 | n/a |
| cap 128 + round robin, 21 slots | 40 | 0 |
| cap 128 + round robin, 25 slots | 40 | 0 |
| `STRATA_Q36_FIXED_SLOTS=1` | 40 | 0 |

The set is at its ceiling, so this only shows no large loss. The slot policy changes which experts sit in VRAM, not the arithmetic of one expert (a hit runs the GPU path, a miss the CPU path; those
two paths differ numerically, as in `slots.md`), so a different placement changes the greedy text slightly. Perplexity is #101 and not measured here.

## 5. Not done

- Predictor-driven slot scores (#99 item 4) and the time between topic switches at a finer scale than the 64-token windows.
- 4,096-token generations; windows are in the curve JSON for 512 and 1,024 tokens.
- Slot reserve below 25 slots needs nothing; above 25 the engine refuses (3,277 MiB free). More slots would need the group A copies or the 498 MiB rounding (#94 items 3 and 4).
- Concurrent sessions and images with 25 slots (158 MiB free).
- Only the session offset of 3% between 3.0 and 3.25 is unexplained.

## Files

- `strata/slot-tuning/strata-slot-tuning.patch`: apply on the tree of `strata/combined/` (series, then `strata-chat-latency.patch`), then build as in `strata/combined/BUILD.md`. NOTES.md there.
- `bench/serve/slot_session.py`: the bench script (chat or curve mode, VRAM free, engine counters). `bench/serve/chat_probe.py` gained `PROBE_URL` and `PROBE_OUT`.
- `strata/slot-tuning/run/tables.py`: the tables above from `strata/slot-tuning/evidence/`.
- Progress rows: series "slot-tuning ... (node 0)" in `bench/history.jsonl`.
