# Qwen3.5-2B-MoE-A1.3B in SGLang: stock against the krata decode kernel

Model: [bayliner1980/Qwen3.5-2B-MoE-A1.3B](https://huggingface.co/bayliner1980/Qwen3.5-2B-MoE-A1.3B), bf16.
32 experts of width 192, top-12, shared expert of width 32, hidden 2048, 24 layers. It fits on one 12 GB GPU.

Two variants: SGLang with the krata expert kernel (decode 2.7% slower than stock), and a standalone runner
with one fused decode kernel (decode 1.8% faster per token than stock, prefill 1.1 to 1.3 times slower).

## Results

RTX 3060 at 170 W, `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
(SGLang 0.5.23), one request at a time. Median of 5 runs, min to max in brackets. Measured 2026-11-27;
all stock runs first, then all krata runs.

| Test | Stock | krata |
|---|---|---|
| Decode, tok/s (128 in, 512 out) | 110.32 [110.29, 110.33] | 107.32 [107.29, 107.38] |
| Decode, ms per token | 8.99 | 9.24 |
| Prefill 512, input tok/s | 7565 [7540, 7648] | 7575 [7445, 7607] |
| Prefill 2048, input tok/s | 9889 [9792, 9939] | 9912 [9827, 9935] |
| Prefill 8192, input tok/s | 9658 [9624, 9668] | 9624 [9578, 9632] |
| TTFT at 512 / 2048 / 8192 tokens, ms | 64.5 / 204.6 / 845.7 | 64.9 / 204.1 / 848.5 |

Prefill uses stock code in both columns, so those rows only show run-to-run noise.
The greedy 64-token output for one fixed prompt is the same text in both variants.
Raw output: `bench/qwen35_evidence/`.

## What the krata variant changes

`sglang_models/qwen35_moe.py` is an SGLang external model package. When a layer sees one token, the 12 routed
experts run in one call of `forward_routed` (`moe_common.cuh`). Router, shared expert, attention, DeltaNet and
all larger batches stay on stock SGLang. There is no batched bf16 prefill kernel in this repo.

The kernel change: `forward_routed` runs without a shared expert, and more than 12 slots is now an error.
Before, 12 routed experts plus the shared expert dropped the 13th slot without any message.

Not measured: where the extra 0.25 ms per token goes.

## Loading in SGLang

The published checkpoint does not load in SGLang 0.5.23: `Qwen3_5MoeTextConfig` has no
`full_attention_interval`. Its tensors are also named `model.language_model.*`, which the text-only class does not
read (from the source; the load stops at the config error first). `bench/prepare_qwen35_text.py` adds the config
field and renames the tensors; tensor data is unchanged. SGLang itself is not modified.

The GGUF files of this model are not used: this SGLang version rejected Qwen3.5 GGUF files in an earlier test
(`Unknown gguf model_type: qwen3_5_text`).

## Run it

```sh
python3 bench/prepare_qwen35_text.py ~/q35moe/models/Qwen3.5-2B-MoE-A1.3B ~/q35moe/models/q35moe-sglang
MODEL_DIR=~/q35moe/models/q35moe-sglang GPU=1 GAP=10 bench/sglang_qwen35.sh stock
MODEL_DIR=~/q35moe/models/q35moe-sglang GPU=1 GAP=10 bench/sglang_qwen35.sh krata
```

Server settings for both: context 16384, 8 running requests, decode CUDA graphs up to batch 8,
`--mem-fraction-static 0.7` (0.85 runs out of memory while capturing the prefill graphs), radix cache off.

GPU tests: `pytest test_routed.py test_rejects.py test_active_moe.py test_edge_cases.py` (20 passed on the 3060).

## Standalone runner

`qwen35_runner.py` runs the model without SGLang. Weights are bf16.

- Decode: `qwen35.cu` runs one token (embedding, 24 layers, output head, argmax) in one cooperative kernel
  launch, with fp32 activations.
- Prefill: dense matrix products and attention stay in cuBLAS and torch. `qwen35_prefill.cu` adds the routed
  experts on bf16 tensor cores (tokens grouped by expert, tiled on the device), RMSNorm, and the DeltaNet conv,
  delta rule and gated norm. It is a set of fused kernels, not one kernel for the whole prefill.

RTX 3060, same token counts as above, 2026-11-27, stock rerun in the same session. Median of 5 runs, min to max
in brackets. Raw output: `bench/qwen35_evidence/prefill_kernels/`.

| Test | Stock SGLang | Standalone | Standalone before the prefill kernels |
|---|---|---|---|
| TTFT at 512 tokens, ms | 65.7 [60.8, 66.4] | 73.3 [73.3, 73.4] | 296.1 |
| TTFT at 2048 tokens, ms | 205.6 [204.6, 207.7] | 259.7 [259.5, 259.9] | 550.6 |
| TTFT at 8192 tokens, ms | 852.7 [848.4, 858.3] | 1088.4 [1079.7, 1097.8] | 2296.7 |
| Decode, ms per token | 9.01 [9.00, 9.01] | 8.85 [8.84, 8.85] | 8.85 |
| Decode, tok/s | 110.14 | 112.97 | 113.01 |

The standalone prefill does not beat stock. Its numbers also have no server in them (no HTTP, tokenizer or
scheduler), which favours the standalone column, so the true prefill gap is larger by an unmeasured amount and
the decode gain may be only that.

Where the time goes at 2048 tokens (profile with a device sync after every part, so the parts add to a little more
than the total): DeltaNet layers 118 ms, of which its three kernels 51 ms; MoE 100 ms, of which the routed expert
kernel 82 ms; attention 30 ms. Timed alone, cuBLAS reaches about 25 TFLOP/s on these matrix products and the
expert kernel about 16 (estimated from shapes and times). The delta rule is the slowest of the small kernels,
about 2.4 ms per layer, and neither wider lane groups nor deeper prefetch improved it.

Why decode gains so little: a token reads about 2.7 GB of bf16 weights (estimated from the tensor shapes), at
least 7.4 ms at the card's 360 GB/s.

Correctness: the prefill kernels are compared with fp32 torch on random weights (`test_qwen35_prefill.py`), and
the whole model with `transformers` 5.19 in fp32 (`test_qwen35_runner.py`). On a 34-token prompt every decode
position has logit cosine above 0.999. Prefill stays above 0.98: over every prefix of that prompt the kernels
scored 0.9869 at worst and 0.9971 on average, and `transformers` in bf16 scored 0.9837 at worst. Not checked
against a reference: contexts longer than 340 tokens. Peak GPU memory for a 16384-token prefill: 4.9 GB.
All GPU tests of this directory listed above and these passed together on the 3060 (43 tests).

```sh
QWEN35_DIR=~/q35moe/models/q35moe-sglang pytest test_qwen35_runner.py test_qwen35_prefill.py
python3 bench/qwen35_standalone.py ~/q35moe/models/q35moe-sglang standalone.json
```
