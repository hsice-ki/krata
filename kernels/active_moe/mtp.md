# MTP drafting on the RTX 3050

Question: does the GGUF's own multi-token-prediction (MTP) block speed up whole-model decode of
`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` on this card, at 4k context, and what does it cost in VRAM?

Setup: Strata 0.1.62 source build (unmodified, `strata/BUILD.md` recipe, own copy in
`~/krata-work/mtp-measure/Strata`), front end `serve/server.py` with the installed preset's arguments
(`--native <gguf> --max-context 4096 --prefill auto --kv q4_0`), greedy, 256 tokens, 7 runs after one warm-up.
Every server run held the GPU 0 lock. Host clocks and load were logged before and after each run.
Raw data: [`bench/mtp/raw/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/mtp/raw). Scripts: [`bench/mtp/`](bench/mtp/).

## Result

Decode tok/s, median of 7 (min to max). Four prompts: the benchmark prompt, code, prose, list.

| Session | Setting | bench | code | prose | list |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | MTP off | 24.21 (23.70 to 24.48) | 24.16 | 24.17 | 24.34 |
| 1 | `--mtp 4` | 24.13 (24.00 to 24.28) | 33.16 | 21.55 | 25.61 |
| 1 | `--mtp 2` | 28.49 (27.61 to 28.81) | 34.79 | 28.90 | 31.54 |
| 2 | MTP off (repeat) | 24.64 (24.46 to 24.74) | 24.41 | 24.63 | 24.50 |

Draft acceptance (accepted drafts / offered drafts, from the engine log, 7 runs per prompt):

| Setting | bench | code | prose | list |
| --- | ---: | ---: | ---: | ---: |
| `--mtp 4` | 39.2% | 68.1% | 31.1% | 42.1% |
| `--mtp 2` | 55.4% | 80.1% | 54.1% | 64.9% |

Against the same-session MTP-off baseline (session 1, 24.21 tok/s on the benchmark prompt):

- `--mtp 2`: +18% on the benchmark prompt, +44% on code, +20% on prose, +30% on list.
- `--mtp 4`: no gain on the benchmark prompt (-0.3%), +37% on code, -11% on prose, +5% on list.

Session 2 repeats the MTP-off baseline and differs from session 1 by +1.8% on the benchmark prompt. Host
load average was 19 to 23 during most runs (other workers on the host), so the differences below about 3%
are not meaningful.

## Startup and VRAM

- Starts at `--max-context 4096` in every session, with MTP on and off.
- The engine loads the GGUF's MTP block whenever the file has it, with or without drafts. The log line is the
  same in all four sessions: `MTP block loaded, 1.27 GiB of VRAM free`. `nvidia-smi` shows 7750 MiB used
  after load in every session.
- So for this engine the block's VRAM cost is already in every baseline run, including the earlier
  "0.1.62 source build" rows. `--mtp 0` or no `--mtp` only turns the drafting off. The "about 1 GB more VRAM"
  in #60 does not apply to this build.
- Expert placement is the same as the other baseline rows: 0 of 256 experts per layer in VRAM, 18.75 GiB in
  pinned host memory.

## Front end flags

The installed front end writes `--mtp <folder>` and `--spec 4 --spec-min-p 0.5` for `--mtp on`. This family's engine
ignores them: its log says `ignoring --mtp .../mtp/rt (this family's MTP is the GGUF's own block: --mtp N drafts)`
and `ignoring --spec 4`. With that form the run had `drafts accepted 0 of 0`, which is why the first MTP-on
run (session 1 before the fix) was not a measurement and is not in the table. The working form is `--mtp N`,
N = 0 to 7 drafts per step.

## Union of experts in a verify window (issue #60 item 3)

Read from the code, not measured. In the hybrid path (`engine/src/qwen35/q36_engine.cu`, `moe_hybrid_cpu`) the
missed routes of a window of T rows are grouped by expert. Each expert gets one CPU job that carries up to
`MAXT = 8` rows (`ExpertJobMulti`), so the expert's weights are read once per window for those rows. The
GPU-resident path (`moe_hybrid_gpu`) also takes all rows of a window together. So the union is used, and the
expected saving per token is the reuse figure in `profile.md` (20% less CPU expert work at 2 tokens).

This run had no resident experts (0 of 256 per layer), so every expert went through the CPU pool. The
decode-time saving was not split out by path, so the union effect is not measured here.

## Not measured

- Greedy text equality between MTP on and off. The engine verifies every draft, so the text should match the
  plain greedy text, but the outputs were not compared here.
- Prefill with MTP on (only decode was run).
- Depth 1, 3, 5 to 7. Depths 2 and 4 are the only ones run.
- Any change to the engine. None was made.
- Other 3050 experts in VRAM together with MTP (the spare VRAM is 1.27 GiB, so a hot set is not possible at the
  same time with this build's buffers).

## Next

Use `--mtp 2` as the decode baseline for this card in the next whole-model rows (about 18 to 30% faster on the
four prompts here, with acceptance 54 to 80%). Check greedy text equality and prefill before making it the
default.

## Follow-up (issue #60 part 2)

Session 3 on the same build, 7 runs per number, GPU 0 lock per server run. Raw: [`bench/mtp/raw/followup/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/mtp/raw/followup).
Scripts: `bench/mtp/mtp_full.py` (greedy texts, decode, prefill, long output) and `bench/mtp/mtp_session.sh`.

- **Greedy text.** The non-streamed greedy completion of each of the four prompts (256 tokens) is byte-identical
  between MTP off and `--mtp 1`, `2`, `3`, `4`. Speculative decoding is exact in this build.
- **Depths 1 and 3** (bench and code prompts, 7 runs, same session as the off baseline): see the table in
  `results.md`. Depth 1 is fastest on the benchmark prompt (29.3 tok/s, acceptance 72%). Depth 4 is fastest on code (35.8 tok/s).
- **Prefill** (2,393 to 2,398 prompt tokens, 7 runs, one output token): off 149.5 tok/s, `--mtp 2` 145.0, `--mtp 4` 145.1.
  Prefill is about 3% slower with MTP on. Depths 1 and 3 were not run for prefill.
- **Long output** (1,024 tokens, a story prompt that does not end early): off 23.54 tok/s, `--mtp 2` 27.14 tok/s
  (+15%), acceptance 56.8%.
- The first two long prompts stopped at 560 and 851 tokens (end of text) and are kept under `raw/followup/discarded/`.
  They are not in the table.

Session-to-session spread: the MTP-off baseline was 24.21 and 24.64 in session 1 and 2, and 24.25 in session 3. The
`--mtp 2` benchmark-prompt number was 28.49 in session 1 and 27.44 in session 3. Differences below about 3% are not
meaningful.
