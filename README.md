# krata

Running a 35B mixture-of-experts model fast on one 8 GB graphics card.

The model is `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (22.9 GB, 256 experts per layer, 8 routed experts plus a shared expert per token).
The card is an RTX 3050 with 8 GB. Most of the model does not fit in VRAM, so the experts live in pinned host memory and each token
is split between the GPU and the CPU. krata is a patched [Strata](https://github.com/Niko1221/Strata) engine plus our own CUDA kernels
that make that split fast. Everything below was measured on one machine, one CPU socket, one card.

## Results on the RTX 3050

Decode is tokens per second while the model writes. Prefill is prompt tokens per second while it reads.
Stock is the unmodified Strata 0.1.62 source build on the same host.

| | Stock Strata | krata | Change |
| --- | ---: | ---: | ---: |
| Decode (bench, `--mtp 1`) | 32.44 tok/s | 50.31 tok/s | +55.1% |
| Prefill (2,397-token prompt) | 145.3 tok/s | 719.9 tok/s | 4.95x |
| Engine start (cold file cache) | 53.3 s | 25.6 s | 2.1x |

The first two rows are 3 paired A-B-A runs of the combined build against stock, same session, greedy sampling, thinking off.
Every benchmark is logged with its commit and run count in the [progress table](kernels/active_moe/results.md#progress).

Chat, measured with the scripted 6-turn `chat_probe.py` against the live server (krata before and after the chat changes, not stock):

| | Before | After |
| --- | ---: | ---: |
| First token of each turn (13 to 855 prompt tokens) | 3.3 to 3.5 s | 0.33 to 0.46 s |
| Decode, 300-token replies | 39.5 tok/s | 45.4 tok/s with slot tuning, 49.2 tok/s with prefetch on |

The decode gain is 3 reliable paired runs per change; the 49.2 figure is a separate pair measured against its own 45.8 baseline.

llama.cpp on the same card and file (`--n-cpu-moe 30`, tuned to the most offload that fits 8 GB) reached 24.7 to 27.4 tok/s decode and
164 to 218 tok/s prefill. It was not rerun on the final build.

### Where the gain came from

Each row is a measured change, in the order it was made. Rows 2 to 6 are paired A-B-A runs in a single session; later rows use a chat or
bench protocol that starts cold, so read each row against its own baseline, not against the row above.

| Step | Decode | Prefill | What it does |
| --- | ---: | ---: | --- |
| Stock Strata, MTP off | 24 to 27 tok/s | 149 | the unmodified engine (session drift is about 5%) |
| NUMA first touch of the host experts | +59% | same | experts sat on one memory node; now each CPU thread reads its own (24.1 to 38.4 tok/s on both sockets, the single-socket numbers below start from the next row) |
| MTP drafting, depth 1 | +21% | same | the model drafts one token ahead and checks it; greedy text identical |
| Freed decode copies as expert slots | 32.4 to 49.2 | same | frees 1.93 GiB of VRAM and keeps the hottest experts on the GPU |
| Layer-major prefill | same | 145 to 753 | streams each layer's experts over PCIe once per prompt instead of once per 512-token chunk |
| Fast engine load (12-thread fill) | same | same | engine start 41.6 / 53.3 s to 20.4 / 25.6 s |
| Chat: chunked path up to 512 tokens, layer-major above | same | short prompts 0.4 s | removes the 3.3 s wait on a short message |
| Chat: prefix reuse | same | next turn 0.38 s | keeps the thinking block so the engine reuses the conversation (1,677 of 1,700 tokens) |
| Slot policy: rebalance cap 128, round robin, 25 slots | chat 39.5 to 45.4 | same | late layers were never refreshed; now every layer is |
| Expert prefetch during GPU attention | 46.4 to 49.9 bench, 45.8 to 49.2 chat | same | pulls the predicted missed experts into the CPU cache while the GPU runs attention; opt in with `STRATA_Q36_PREFETCH=1` |

### Our kernels, alone

The fused MoE kernel (`kernels/active_moe`) computes one MoE block (router, 8 routed experts, shared expert) for all 40 layers in one
persistent kernel with INT8 `dp4a`, and a batched INT8 tensor-core version for prefill. These rows are the MoE block only, not a
whole-model speed, with every layer's experts assumed to be on the GPU.

| | Result | Share of the card's limit |
| --- | ---: | ---: |
| MoE block, decode | 157.7 tok/s (6.34 ms per token) | 58.3% of memory bandwidth peak |
| MoE block, prefill (2,397 tokens) | 2,061 tok/s | 25.2% of bandwidth peak, 11.3% of INT8 tensor peak |

Bandwidth peak is 224 GB/s (memory clock times bus width); a device-to-device copy reaches 207.5 GB/s (92.6%).

### What limits it now

- **Decode** is bound by the CPU expert phase: experts that miss the GPU slots are computed on the CPU from pinned host memory.
- **Prefill** is bound by PCIe 3.0 x8 (6.14 GB/s). A 2,397-token prompt streams about 19.6 GB of experts per pass.
- Prefill gains depend on prompt length: 2,397 tokens 4.95x, 1,024 tokens 2.8x, 256 tokens none (one chunk, same work).

### Limits of these numbers

- One host (2 x Xeon E5-2650 v4, 60 GB RAM, one socket used), one card, one model file. Dual socket is parked.
- The expert slots change the greedy text. Output is coherent and scores 40 of 40 on our question set, which is at its ceiling.
  Perplexity and log-probabilities are not measured yet, so quality is not proven equal to stock.
- Prefix reuse does not happen with expert slots off, cause not found.
- Prefetch is measured at +7.6% decode but the L3 hit counters could not be read on the host, so the cache effect is inferred.
- Chat is one user at a time, 4,096 tokens of context.
- Prompts of about 130 to 512 tokens still wait about 3.4 s for the first token.

## How to run

On the GPU host, with the combined build in place (see [`strata/combined/BUILD.md`](kernels/active_moe/strata/combined/BUILD.md)):

```sh
./serve.sh start      # OpenAI-compatible API and web chat on http://127.0.0.1:8080
./serve.sh stop
```

To reproduce a number, `bench/paired.py` starts both engine settings itself under the GPU lock and the run owner, so nothing is left behind
(usage and the reliability rules are at the top of the file):

```sh
python3 kernels/active_moe/bench/paired.py --baseline "<server cmd A>" --variant "<server cmd B>" \
    --ready-url http://127.0.0.1:8150/v1/models --label-a stock --label-b krata --decode-only --log
```

Full tables, raw output, the setup and every benchmark row: [`kernels/active_moe/results.md`](kernels/active_moe/results.md).

## Read more

- [`results.md`](kernels/active_moe/results.md): every benchmark, with the progress log.
- [`writeup.md`](kernels/active_moe/writeup.md): the fused kernel and how it works.
- [`combined.md`](kernels/active_moe/combined.md): the patch series and the combined build.
- [`slot_tuning.md`](kernels/active_moe/slot_tuning.md), [`expert_prediction.md`](kernels/active_moe/expert_prediction.md), [`layer_major.md`](kernels/active_moe/layer_major.md), [`prefix_reuse.md`](kernels/active_moe/prefix_reuse.md), [`chat_latency.md`](kernels/active_moe/chat_latency.md): one write-up per change.
- [`profile.md`](kernels/active_moe/profile.md), [`prefill_profile.md`](kernels/active_moe/prefill_profile.md), [`gpu_utilization.md`](kernels/active_moe/gpu_utilization.md): where the time goes.
- [`serve_chat.md`](kernels/active_moe/serve_chat.md): what to expect in chat.
- Raw logs and run data: the [`evidence` branch](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe). A path with `evidence/` or `raw/` in the write-ups that is not in `main` is there.
- Other model: a fused decode kernel and tensor-core prefill for Qwen3.5-2B-MoE on an RTX 3060, in [`qwen35_2b_moe.md`](kernels/active_moe/qwen35_2b_moe.md).

## License

[MIT](LICENSE). The Strata patches and the ggml tables come from other MIT projects: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
