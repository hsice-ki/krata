# krata

Hand-written CUDA kernels for mixture-of-experts (MoE) language models, measured on consumer NVIDIA cards.

## Qwen3.5-2B-MoE-A1.3B: speed against stock SGLang

Model: [bayliner1980/Qwen3.5-2B-MoE-A1.3B](https://huggingface.co/bayliner1980/Qwen3.5-2B-MoE-A1.3B), bf16,
32 experts, 12 active per token, one 12 GB GPU. Hardware: RTX 3060 at 170 W. Stock baseline: SGLang 0.5.23
(`lmsysorg/sglang`), run on the same card in the same session. Median of 5 runs.

**Decode (one token at a time):** the standalone runner is 1.8% faster than stock.

| | Stock SGLang | krata standalone | Change |
|---|---|---|---|
| Decode, ms per token | 9.01 | 8.85 | 1.8% faster |
| Decode, tokens per second | 110.1 | 113.0 | +2.6% |

**Prefill (time to first token):** the standalone runner still takes longer than stock, but it is 2 to 4 times
faster than the first version of this work.

| Prompt tokens | Stock SGLang | krata standalone | krata first version | Standalone time vs stock | Standalone vs first version |
|---|---|---|---|---|---|
| 512 | 65.7 ms | 73.3 ms | 296.1 ms | 12% longer | 4.0x faster |
| 2048 | 205.6 ms | 259.7 ms | 550.6 ms | 26% longer | 2.1x faster |
| 8192 | 852.7 ms | 1088.4 ms | 2296.7 ms | 28% longer | 2.1x faster |

**SGLang with the krata MoE kernel:** decode is 2.7% slower than stock (107.3 vs 110.3 tokens per second). The
kernel handles only the routed experts, one token at a time, and the stock path was already close to the memory
bandwidth limit. An exact bf16 kernel cannot go much faster on this card: a token reads about 2.7 GB of weights,
which takes at least 7.4 ms at 360 GB/s, against 8.85 ms measured.

The standalone numbers contain no HTTP, tokenizer or scheduler time, so they favour the standalone runner. The
real prefill gap to stock is therefore somewhat larger than shown.

### What is in the kernels

- `kernels/active_moe/qwen35.cu`: one cooperative kernel runs a whole decode step (all 24 layers, output head,
  argmax). Activations are fp32.
- `kernels/active_moe/qwen35_prefill.cu`: bf16 tensor-core expert matrix products (tokens grouped by expert),
  RMSNorm, and the Gated DeltaNet conv, delta rule and gated norm. Dense matrix products and attention stay in
  cuBLAS and torch.
- `kernels/active_moe/sglang_models/`: an SGLang external model package that sends single-token MoE decode to
  the kernel. Used for the SGLang row above only.

### Correctness

- Decode logits match `transformers` in fp32 with cosine similarity above 0.999 on a 34-token prompt.
- Prefill logits stay above 0.98 cosine. For reference, `transformers` itself in bf16 scores 0.984 at its worst
  prefix on the same prompt.
- 43 GPU tests pass on the RTX 3060 (`test_qwen35_runner.py`, `test_qwen35_prefill.py`, and the routed and reject
  tests). Lint is clean.
- Not checked: outputs against a reference beyond 340 tokens, and decode speed at long context.

### How to run

Prepare the checkpoint once, then time the standalone runner (one command, from the repo root):

```sh
python3 kernels/active_moe/bench/prepare_qwen35_text.py ~/models/Qwen3.5-2B-MoE-A1.3B ~/models/q35moe-sglang
python3 kernels/active_moe/bench/qwen35_standalone.py ~/models/q35moe-sglang standalone.json
```

Full details, the SGLang comparison, and the raw results are in
[`kernels/active_moe/qwen35_2b_moe.md`](kernels/active_moe/qwen35_2b_moe.md) and
[`kernels/active_moe/bench/qwen35_evidence/`](kernels/active_moe/bench/qwen35_evidence/).

## Earlier kernels

- [`kernels/active_moe`](kernels/active_moe/writeup.md): one fused CUDA kernel for the Qwen3.6-35B-A3B
  MoE decode step (8 routed experts plus the shared expert), in bf16 and on GGUF quantized experts. Matches the
  reference math on real model weights. [Results](kernels/active_moe/results.md): prefill and decode on an RTX 3050,
  bandwidth as a percentage of peak, compared with Strata and llama.cpp. [GPU utilization](kernels/active_moe/gpu_utilization.md): measured tensor-core and CUDA-core peaks, how much of each the kernel uses, and where the unused units could help.
  [Benchmark timing](kernels/active_moe/test_timing.md): one benchmark takes 257 s; where the time goes and the fast protocol (80 s, same numbers).
