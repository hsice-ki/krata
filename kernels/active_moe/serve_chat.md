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

## What to expect on simple chat

- **Streaming speed: about 40 to 47 tok/s** for a normal reply (the first four 300-token replies: 41 to 47). It drops to about 39 tok/s when the history is about 1,000 tokens. Very short replies (10 to 18 tokens) show 32 to 58 tok/s, but a few tokens are a noisy measurement. A 300-token answer streams for about 7 s.
- **First token: depends on the prompt path.** With layer-major on, every message waits about 3.4 s, even a 13-token "hi", because the prompt path streams all experts over PCIe once. With it off, short messages (up to about 128 prompt tokens) answer in about 0.4 s (the CPU expert path), a prompt of a few hundred tokens takes about 3.5 s (one streamed chunk), and 700 to 1,000 tokens take about 6.7 s (two chunks).
- **Every turn re-reads the whole conversation.** The engine log says `0 reused + N read` on every turn, in both modes, so the first-token time grows with the history (it does not stay at the cost of the new message). Cause not found, see the issue for prefix reuse.
- **Context is 4,096 tokens** (history plus reply). 8k context was refused for lack of VRAM on this card.
- **One user at a time.** The slots, the pinned expert copy and the GPU are one shared resource, and the server holds the GPU lock while it runs.
- **The text differs a little from the plain engine.** Expert slots compute some experts on the GPU with another numeric path, so the same prompt can give a different (coherent, so far correct) answer than the CPU-only path (#94, #100). Perplexity is not measured yet (#101).
- **Warm-up is small in chat.** Round 2 was 2 to 12% faster on the first turns than round 1 (slots had adapted); the replacement cap keeps them adapting slowly (#99).

## Which prompt path to use

For chats that stay short (a few messages, under about 500 tokens of history) `KRATA_LAYER_MAJOR=0` feels much quicker (0.4 s first token for the first messages). For long histories or pasted documents (over about 500 tokens) layer-major is twice as fast (3.4 s against 6.7 s). The best of both (layer-major only above one chunk of 512 tokens) needs a small engine change, see the issue.

## Not measured

- Concurrent requests, long chats close to 4,096 tokens, image input, tool calling.
- Quality under the slot path (no perplexity yet).
- Prefix reuse across turns (it did not happen).
