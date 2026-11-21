# Chat against the tuned server: what to expect

`./serve.sh start` (repo root) runs the combined Strata build (PR #102) as an OpenAI-compatible server with the Strata web chat page on one port.
Qwen3.6-35B-A3B-UD-Q4_K_XL, RTX 3050 (8 GB), one CPU socket, `--mtp 1`, 21 expert slots per layer, 4,096 tokens of context.
From another machine: `ssh -N -L 8080:127.0.0.1:8080 <host>` and open `http://localhost:8080/`. The API is `http://localhost:8080/v1` (OpenAI), the model name comes from `/v1/models`.

## Measured, 2026-11-20

A scripted 6-turn conversation, streamed, greedy, thinking off, max 300 tokens per reply (`bench/serve/chat_probe.py`). Each turn sends the whole history.
"First token" is the time from sending the request to the first streamed text. Speed is tokens per second from the first to the last token.

Layer-major prompt prefill ON (`KRATA_LAYER_MAJOR=1`, the default of `serve.sh`):

| Turn | Prompt tokens | Reply tokens | First token | Speed |
| --- | ---: | ---: | ---: | ---: |
| hi | 13 | 10 | 3.50 s | 58.6 tok/s |
| process vs thread | 43 | 300 | 3.34 s | 41.2 tok/s |
| Python example (follow-up) | 365 | 300 | 3.50 s | 42.8 tok/s |
| explain line by line | 683 | 300 | 3.47 s | 46.6 tok/s |
| haiku | 998 | 18 | 3.43 s | 32.1 tok/s |
| what to cook (new topic) | 1,037 | 300 | 3.43 s | 38.9 tok/s |

The same conversation run a second time on the same server (expert slots warmed by the first run): first token 3.3 to 3.5 s on every turn, speed 48.2, 46.3, 43.6, 46.3, 31.7 and 39.0 tok/s.

Chunked prompt path (`KRATA_LAYER_MAJOR=0`), fresh server:

| Prompt tokens | 13 | 43 | 365 | 683 | 998 | 1,037 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | 0.45 s | 0.42 s | 3.48 s | 6.66 s | 6.61 s | 6.75 s |
| Speed (tok/s) | 58.2 | 41.1 | 42.6 | 46.7 | 32.0 | 39.0 |

MTP drafting accepted 86 to 92% of the offered draft tokens on the 300-token replies (for example 139 of 160, 143 of 156, 142 of 157, 138 of 161).

## Measured with the prompt rule (issue #105), 2026-11-20

`serve.sh` now defaults to one mode: prompts up to 512 tokens take the chunked path, longer ones layer-major
(`KRATA_LAYER_MAJOR=1`, the default). Measured with `strata/chat-latency/run/first_token.py` (paired A-B-A, node 0, details in
[`chat_latency.md`](chat_latency.md)):

| Prompt tokens | 22 | 71 | 125 | 383 | 723 | 1,093 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token, rule | 0.56 s | 0.80 s | 0.71 s | 3.35 s | 3.42 s | 3.47 s |
| First token, chunked only | 0.56 s | 0.78 s | 0.70 s | 3.35 s | 6.61 s | 6.97 s |

The first-token time is 0.6 to 0.8 s for prompts up to about 120 tokens and about 3.4 s from 129 to about 1,100 tokens, with
the same greedy text in both paths. Decode is unchanged. The six-turn `chat_probe.py` table below was measured before this rule
and still shows layer-major on every turn.

## Measured with the prompt rule and prefix reuse (issues #105 and #106), 2026-11-20

`serve.sh` defaults: `KRATA_LAYER_MAJOR=1` (the rule) and `KRATA_PRESERVE_THINKING=1` (past replies keep their think block, so
each turn reuses the held conversation state, see [`prefix_reuse.md`](prefix_reuse.md)). Engine: the combined build plus
`strata/chat-latency/` and the front end plus `strata/prefix-reuse/01-keep-think-blocks.patch`. Same 6-turn `chat_probe.py`, one round, fresh server:

| Turn | Prompt tokens | Reused (engine log) | Reply tokens | First token | Speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| hi | 13 | 0 | 10 | 0.46 s | 57.7 tok/s |
| process vs thread | 47 | 23 | 300 | 0.36 s | 41.2 tok/s |
| Python example (follow-up) | 373 | 347 | 300 | 0.40 s | 42.7 tok/s |
| explain line by line | 695 | 672 | 95 | 0.38 s | 46.2 tok/s |
| haiku | 810 | 789 | 20 | 0.33 s | 36.2 tok/s |
| what to cook (new topic) | 855 | 829 | 300 | 0.34 s | 36.8 tok/s |

Every turn reads only its new 21 to 26 tokens, so the first token stays at 0.33 to 0.46 s however long the history is
(3.3 to 3.5 s per turn before). The replies differ from the earlier tables (shorter turn 4) because the prompt now carries
the empty think blocks. Prefix reuse with expert slots off (`KRATA_EXPERT_VRAM=0`) did not happen, cause not found
(`prefix_reuse.md`).

## What to expect on simple chat

- **Streaming speed: about 40 to 47 tok/s** for a normal reply (the first four 300-token replies: 41 to 47). It drops to about 39 tok/s when the history is about 1,000 tokens. Very short replies (10 to 18 tokens) show 32 to 58 tok/s, but a few tokens are a noisy measurement. A 300-token answer streams for about 7 s.
- **First token: about 0.4 s per chat turn.** With prefix reuse only the new message is read, so a normal chat turn answers in 0.33 to 0.46 s. A single new prompt (a pasted document, a first message) depends on its length: up to about 120 tokens 0.4 to 0.8 s (the CPU expert path), from 129 tokens to about 1,100 about 3.4 s (one streamed copy of the experts; the chunked path before #105 took 6.7 s above 512 tokens).
- **Every turn re-reads the whole conversation (before the fix).** The engine log says `0 reused + N read` on every turn, in both modes, so the first-token time grows with the history. Cause: the chat template drops the empty think block of past assistant turns, so the history is not a prefix of the held state. With `STRATA_PRESERVE_THINKING=1` (patch in `strata/prefix-reuse/`) turn 3 reuses 347 of 373 tokens; see `prefix_reuse.md`.
- **Context is 4,096 tokens** (history plus reply). 8k context was refused for lack of VRAM on this card.
- **One user at a time.** The slots, the pinned expert copy and the GPU are one shared resource, and the server holds the GPU lock while it runs.
- **The text differs a little from the plain engine.** Expert slots compute some experts on the GPU with another numeric path, so the same prompt can give a different (coherent, so far correct) answer than the CPU-only path (#94, #100). Perplexity is not measured yet (#101).
- **Warm-up is small in chat.** Round 2 was 2 to 12% faster on the first turns than round 1 (slots had adapted); the replacement cap keeps them adapting slowly (#99).

## Which prompt path to use

No choice is needed any more: the default (`KRATA_LAYER_MAJOR=1`) runs the chunked path up to 512 prompt tokens and layer-major above, see the measured table above and [`chat_latency.md`](chat_latency.md). `KRATA_LAYER_MAJOR=0` still forces the chunked path for every prompt.

## Not measured

- Concurrent requests, long chats close to 4,096 tokens, image input, tool calling.
- Quality under the slot path (no perplexity yet).
- Prefix reuse across turns (it did not happen).
