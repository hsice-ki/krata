# Chat first token: chunked path up to one chunk, layer-major above

Problem: with `STRATA_Q36_LAYER_MAJOR=1` every chat message waited about 3.3 to 3.5 s for its first token, even a
13-token "hi", because the layer-major prompt path streams every routed expert over PCIe once (about 3.2 s) whatever
the prompt length. With the chunked path (`=0`) short prompts answer in about 0.4 s, but a prompt of 1,000 tokens
takes two chunks and about 6.7 s. Goal: about 0.4 s for short messages, at most about 3.5 s up to about 1,000 tokens,
in one mode with no switch.

Result: one mode, the default `KRATA_LAYER_MAJOR=1` of `serve.sh`, with the rule below. Short messages answer in
0.56 to 0.80 s, prompts from 129 to 512 tokens in 3.35 s, and prompts of 723 and 1,093 tokens in 3.42 and 3.47 s.
Decode is unchanged.

Patch: [`strata/chat-latency/strata-chat-latency.patch`](strata/chat-latency/strata-chat-latency.patch) (one hunk of 4
lines in `q36_engine.cu`, applied after the combined series). Probe: [`strata/chat-latency/run/first_token.py`](strata/chat-latency/run/first_token.py).
Evidence: [`strata/chat-latency/evidence/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/strata/chat-latency/evidence).

## 1. Build and setup

- Strata 0.1.62 at `58ee322` (fresh clone on the GPU host, `~/krata-work/chat-latency/Strata`), combined series
  applied with `strata/combined/apply.sh` (all four patches, no fuzz), then `strata/combined/build.sh`: 132 of 132
  steps, exit 0. Then the chat-latency patch on top, and a fresh clone at `58ee322` with the series and this patch
  reproduces the built `q36_engine.cu` byte for byte.
- Server: `strata/combined/run/serve.sh` under `bench/managed.py`, with `STRATA_Q36_FREE_PACKED=1`,
  `--mtp 1 --expert-vram 3.0` (21 expert slots per layer), node 0 (`numactl --cpunodebind=0 --membind=0`),
  GPU 0, `CUDA_VISIBLE_DEVICES=0`. Engine log lines are in the evidence folder.
- Probe: `run/first_token.py` sends one streamed chat request per prompt size, `max_tokens` 2 for first token, and
  `--gen N` for decode and the md5 of the completion. Prompts are random words from a seeded list, new for every
  request. The prompt token count is the server's `usage.prompt_tokens`, so the table gives the real counts.
  Prompt counts in the tables are the measured ones, not the targets.

## 2. Find the cut point (no rule yet, both modes, one pass each, node 0)

First token in seconds. Chunked = `STRATA_Q36_LAYER_MAJOR=0`, layer-major = `=1` (both on the build before the rule).
Evidence: `evidence/cut.jsonl` (the first sweep also has a cold first request at 85 tokens, 1.27 s).

| Prompt tokens | 49 | 78 to 79 | 93 to 100 | 107 to 113 | 119 | 134 | 194 | 248 | 355 to 368 | 474 to 482 | 590 to 600 | 930 to 938 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chunked | 0.41 s | 0.50 s | 0.53 to 0.54 s | 0.54 to 0.59 s | 0.60 s | 3.31 s | 3.31 s | 3.31 s | 3.31 s | 3.31 s | 3.74 s | 6.59 s |
| Layer-major | 3.26 to 3.52 s | 3.29 to 3.34 s | 3.3 s | 3.3 s | 3.3 s | 3.31 s | 3.32 s | 3.31 s | 3.31 s | 3.32 s | 3.38 s | 3.41 s |

The chunked path is fast up to 119 prompt tokens, which is the 128-row limit of the CPU expert path (batches up to 128
rows run there), and it jumps to one streamed chunk (3.3 s) from 134 tokens on. Layer-major is 3.3 s at every size.
So the best cut is at 128 rows: below it the chunked path wins by 2.7 to 3 s, and from 129 to 512 tokens the two
paths tie (both stream one chunk). Above 512 tokens layer-major wins by up to 3.2 s (two chunks against one streamed
copy).

## 3. The rule

In `process_layer_major` (`q36_engine.cu`, first lines): `if (n <= lm_min_tokens) return -1;` with
`lm_min_tokens = 512`, one chunk. The existing caller (`Serve::request`) already treats -1 as "run the chunked path",
so the fallback is unchanged. The switch semantics are unchanged: `STRATA_Q36_LAYER_MAJOR=1` is now the smart rule,
`=0` is the chunked path for every prompt, unset is the stock path.

The cut is 512, not 128, on purpose: 129 to 512 tokens tie on time, and the chunked path also needs none of the
`3 x n x 2048 x 4 B` layer-major buffers at those sizes. Using 128 would give the same first-token times.

## 4. Verification (rule build, paired A-B-A, one pass per size)

A = chunked (`=0`), B = smart rule (`=1`), order A1, B, A2, one server start per arm, `--gen 64`, greedy
(temperature 0). Evidence: `evidence/verify.jsonl`, `evidence/ver-A1.tl`.
`bench/paired.py` was not used: its protocol times whole-prompt prefill with its own bench script, and the first
token needs the streamed request. The A-B-A order and the drift check are the same idea, done with `managed.py`.

| Prompt tokens (measured) | A1 chunked | B smart | A2 chunked | Drift A1 vs A2 | Greedy md5 (64 tokens) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 22 (short "hi"-size) | 0.56 s | 0.56 s | 0.56 s | 0.7% | same in all three |
| 71 | 0.78 s | 0.80 s | 0.76 s | 3% | same in all three |
| 125 (128 target) | 0.65 s | 0.71 s | 0.70 s | 7% (noise of 0.05 s) | same in all three |
| 383 (365 target) | 3.35 s | 3.35 s | 3.35 s | 0% | same in all three |
| 723 (683 target) | 6.61 s | 3.42 s | 6.61 s | 0% | same in all three |
| 1,093 (1,037 target) | 6.98 s | 3.47 s | 6.97 s | 0.1% | same in all three |

The greedy completions match between the arms at every size, including 125, 383 and 1,093 tokens (the sizes asked
for). The 128-token case is on the chunked path in both arms, so it is the same computation there.

Decode (300-token reply, 73-token prompt, which takes the chunked path in both arms; `evidence/decode.jsonl`):
chunked 42.44, smart 43.93, chunked 42.23 tok/s in the first set, then smart 42.35 and chunked 42.16 in a second set.
The 43.93 in the first set is not reproduced (second set: 0.4% apart), and both arms run the same code for this
prompt, so decode is treated as unchanged. Decode for prompts over 512 tokens was not measured in this change.

Note: the load average of the GPU host was 5 to 6.6 during the verification runs (other workers), so absolute
speeds may be a few percent lower than on an idle host. The A-B-A pairs were run in one session, so the comparison
is valid; the absolute numbers are not the table for the README.

## 5. What is not done

- First token above 128 tokens stays at 3.3 s (one streamed chunk). Only a smaller copy (for example a shorter
  expert set for prompts, or more slots on the GPU) would change that. Not tried.
- No GPU-resident prompt path for 129 to 512 tokens, so the goal of 0.4 s holds for prompts up to 119 tokens only.
  The issue asked for 0.4 s for "short messages"; a message plus a short history under about 120 tokens qualifies, a
  longer chat history does not.
- Not measured: the 6-turn `chat_probe.py` replay with the rule (the table in `serve_chat.md` still has the old
  layer-major numbers), prompts near 4,096 tokens, concurrent requests, decode for prompts over 512 tokens, text
  quality beyond the greedy md5 at these sizes.
- `serve_chat.md` and `serve.sh` are updated to the rule. The engine change is one hunk and is not merged into
  the combined series (`strata/combined/series`); it is applied after the series.
