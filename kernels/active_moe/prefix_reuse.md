# Prefix reuse in multi-turn chat (issue #106)

Measured on the GPU host (RTX 3050, node 0), our combined build, Qwen3.6-35B-A3B-UD-Q4_K_XL, `--mtp 1`, 21 expert slots,
scripted 6-turn chat (`bench/serve/chat_probe.py`, greedy, thinking off, 300 tokens max per reply).

## Result

- **Cause (found):** the chat template drops the thinking block from past assistant turns. The generation prompt for
  thinking off ends with `<think>\n\n</think>\n\n`, but the next request renders that assistant turn as
  `<|im_start|>assistant\n` + reply. The held conversation state therefore diverges 4 tokens before the end of every
  previous prompt, and the engine reuses 0 tokens.
- **Fix (measured):** keep the empty think block for past turns (`preserve_thinking`). Patch 01 does this behind
  `STRATA_PRESERVE_THINKING=1`, in the front end only (no engine change, 9 lines).
- **Measured with the fix:** turn 2 to 6 reuse 23, 347, 672, 789 and 829 tokens and read 24, 26, 23, 21 and 26 new
  tokens. First token is 0.34 to 0.46 s on every turn (before the fix: 3.5 s on turn 3, 6.8 s on turn 6).
- **Turn 3 (the issue's goal):** first token 0.41 s with the fix (chunked prompt path), against 3.49 s without it,
  and the prompt reuses 347 of 373 tokens. The issue's done criterion is met on the default path.
- **Output changes:** the replies are not the same text as before the fix (for example turn 4 starts "Certainly!
  Below is" instead of "Here is a short"; turn 5 stops at 95 tokens instead of 300). Quality is not measured.

## 1. Is there a shared token prefix? No, not after the assistant turn

Debug copy of `serve/server.py` (patch 02, `STRATA_DUMP_GEN_IDS=<file>`) writes the token ids of every `GEN` line the
front end sends to the engine. `bench/serve/prefix_ids.py` (dependency-free, reads the pack's `tokenizer.json`) finds the
first index where request N and request N+1 differ. Baseline run, fresh server, `KRATA_LAYER_MAJOR=0`, `--mtp 1`:

| Turn | Request N ids | Request N+1 ids | First difference at | Text at the difference (request N, then N+1) |
| ---: | ---: | ---: | ---: | --- |
| 2 | 13 | 43 | 9 | `<think>\n\n</think>\n\n` then `Hello! How can` |
| 3 | 43 | 365 | 39 | `<think>\n\n</think>\n\n` then `The difference between a` |
| 4 | 365 | 683 | 361 | `<think>\n\n</think>\n\n` then `Here is a short` |
| 5 | 683 | 998 | 679 | `<think>\n\n</think>\n\n` then `Here is a line` |
| 6 | 998 | 1,037 | 994 | `<think>\n\n</think>\n\n` then `Silicon veins hum` |

In every turn the difference sits exactly at the start of the previous request's generation prompt (its length minus 4):
the history is not a prefix of the next request, and it stops being one at the empty think block.

Where it comes from:

- The server loads the pack's template (`~/.local/share/strata/Strata-data/packs/qwen36-ud-q4_k_xl/tokenizer/chat_template.jinja`,
  the one `serve/server.py` uses, combined tree line 8428). Its assistant branch writes the think block only when
  `preserve_thinking` is true or the message is after the last user query (lines 103 to 108). Every past turn takes the
  `else` branch: `<|im_start|>assistant\n` + content.
- The generation prompt with `enable_thinking` false writes `<think>\n\n</think>\n\n` (template lines 150 to 156). The
  model generates after that block, so the engine's held state contains it.
- The front end passes only `enable_thinking` and `reasoning_effort` from `chat_template_kwargs` to the template
  (`serve/frontend.py` lines 630 to 633). A client cannot set `preserve_thinking` through the API, so the fix has to be in
  the front end (patch 01).

No tokenisation problem: the first 9 (turn 2), 39, 361, 679 and 994 tokens are identical, and the common prefix is exactly
the previous request up to its generation prompt.

## 2. Why the engine does not reuse

Engine: `engine/src/qwen35/q36_engine.cu`, the `--native` path (`strata-q36`), function `request()` and its helpers
(line numbers in the combined tree):

- **One held state per session.** `Engine::Sess::live` is the list of tokens whose recurrent state (30 gated-delta-net
  layers) and K/V cache (10 full-attention layers) are in the GPU buffers. `--batch`/slots give more sessions; the default
  is one (`n_sess` 1).
- **Reuse is all or nothing.** `match_len` (line 3864) returns `live.size()` only when the held tokens are a proper prefix
  of the new prompt (and the pictures agree). Otherwise it returns 0, and the request runs `E.reset()` and clears the
  held tokens (line 3998). The recurrent state cannot be cut back, so there is no partial reuse and no truncation.
- **What is held after a reply.** The prompt tokens that were read, then every generated token that was fed back.
  The last sampled token is not fed (EOS or the length limit), so it is not held. With MTP, the accepted drafts are
  pushed to `live` as well (speculative branch of the decode loop). There is no checkpoint at the end of the prompt or
  at the end of the reply: the state simply stays as it is after the reply.
- **Reuse 0** (`strata serve: session 0: prompt N tokens = 0 reused + N read`, line 4148) therefore means: the new prompt
  is not an extension of the held tokens. In this chat that is the template problem of section 1.
- **After the fix:** `prompt 47 tokens = 23 reused + 24 read`: the held 13 prompt tokens and the 10 reply tokens
  are reused; 24 new tokens are read (the `<|im_end|>` newline and the new user turn).

Limits that do not occur in this chat but matter for other clients: an edited earlier message, a regenerated last reply
(the new prompt is shorter than the held stream) and two chats interleaved in one session all give 0. Fixing them needs
checkpoints (state at the end of a prompt) and more sessions. Not implemented, not measured; the design would need the
GDN state size from the engine's buffer setup. Not needed for the chat in #106.

## 3. Flags and the stock launch

Measured on the GPU host, one bounded run per setting, 3 turns, fix on (`STRATA_PRESERVE_THINKING=1`):

All runs: bounded `managed.py` sessions (`bench/serve/prefix_run.sh`), fix on, 3 turns unless noted, single socket.

| Setting | Turn 2 (prompt 47) | Turn 3 (prompt 373) | First token turn 3 | Decode, reply 1 | Status |
| --- | --- | --- | ---: | ---: | --- |
| default (MTP 1, slots 21, layer-major off), 6 turns | 23 reused + 24 read | 347 + 26 | 0.41 s | 41.4 tok/s | measured (final run, `runs/final6`) |
| MTP off (`KRATA_MTP=0`) | 22 + 25 | 346 + 27 | 0.40 s | 33.4 tok/s | measured |
| layer-major on (`STRATA_Q36_LAYER_MAJOR=1`) | 23 + 24 | 347 + 26 | 3.42 s | 41.4 tok/s | measured |
| no `--kv` flag (`KRATA_NO_KV=1`) | 23 + 24 | 347 + 26 | 0.39 s | 41.6 tok/s | measured |
| expert slots off (`KRATA_EXPERT_VRAM=0`) | 23 + 24 | **0 + 372** | 3.29 s | 36.0 tok/s | measured, cause not isolated |

- **Expert slots off: turn 3 reuses 0.** The ids show a common prefix of 47 tokens between requests 2 and 3, so the
  rendered history is fine. The engine still rejected the match, so its held stream (the 300 reply tokens fed back) must
  differ from the re-tokenised reply text somewhere. Any difference makes the match all-or-nothing 0. The engine does not
  log the sampled tokens, so this is not confirmed. A fix would need the sampled ids logged per request, not done here.
  Slots on keeps reuse, so the default setting is the one that works.
- **Layer-major** does not disable reuse (23 and 347 reused); it only makes every first token cost the full expert
  stream (3.4 s).
- **`--kv q4_0`** is ignored by this engine: its log says `strata-q36: ignoring --kv q4_0 (not an option of this engine)`
  (`q36_engine.cu` line 4263). Removing it changes nothing (measured).
- **MTP off** keeps reuse; the first token is unchanged and decode is slower (33 against 41 tok/s).
- **Stock `strata launch` preset (read only, not started):** the installed launch record
  (`~/.local/state/strata/launch/q36-3050.json`) runs the same engine with `--native <gguf> --max-context 4096 --prefill auto`,
  port 8090, drafting off, no prompt-cache or session flags. The installed front end (0.1.59.1) has no `preserve_thinking`
  and uses the same pack template, so the stock web app has the same mismatch; expected 0 reuse on multi-turn chat
  (not run).

## Fix, patch and what is not measured

- Patch 01 (`strata/prefix-reuse/01-keep-think-blocks.patch`): `openai_to_messages` and `anthropic_to_messages` pass
  `preserve_thinking=True` to the template when `STRATA_PRESERVE_THINKING=1`. No engine change.
- Patch 02 (`strata/prefix-reuse/02-dump-gen-ids.patch`): debug dump of the GEN ids (`STRATA_DUMP_GEN_IDS=<file>`).
- Not measured: output quality with the fix (the text changes, see Result), thinking mode (the default `enable_thinking`
  true: the generation prompt is `<think>\n`, and the history only matches if the client sends the same `reasoning_content`),
  concurrent chats, the cause of the slots-off miss (section 3).
- The baseline (fix off) comparison is from the standing-server runs before the bounded-run rule (sections 1 and Result).

## Reproduce

On the GPU host, from the krata checkout (one bounded run each, lock held only while it runs):

    sh kernels/active_moe/bench/serve/prefix_run.sh base 6
    sh kernels/active_moe/bench/serve/prefix_run.sh fix  6 STRATA_PRESERVE_THINKING=1
    python3 kernels/active_moe/bench/serve/prefix_ids.py <runs>/fix/gen.txt   # ids per turn, first difference

The front end must be the combined `terminal/` with patches 01 and 02 applied (see `strata/prefix-reuse/NOTES.md`).
