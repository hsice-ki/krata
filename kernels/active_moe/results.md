# Results: Qwen3.6-35B-A3B on an RTX 3050 and an RTX 3060

Prefill and decode measurements for three things running the same model file on the same card (the RTX 3050
sections; the RTX 3060 has its own section and covers the kernel only):

- **Strata**, the whole model, started natively with `strata launch`.
- **llama.cpp**, the whole model, started with `llama serve`.
- **The fused kernel** from this folder ([writeup](writeup.md)). It computes the MoE block only, so its rows
  are the MoE part of a token, not a whole-model speed. Read them with that in mind.

Raw output for every number here is in [`bench/`](bench/).

## Setup

| | |
| --- | --- |
| GPU | RTX 3050, 8 GB GDDR6, sm_86. About 240 MB is held by the desktop. |
| Host | 2 × Xeon E5-2650 v4 (48 threads), 60 GB RAM, NVIDIA driver 580.196.07 |
| Model | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (Unsloth, 22.9 GB). Routed experts: gate and up Q4_K, down Q5_K or Q6_K. Shared expert Q8_0. |
| Strata | 0.2.13.1, engine 0.1.59. Preset `q36-3050`: `--gpu 0 --context 4k --kv q4_0 --drafting off --mtp off --vision off --parallel 1` |
| llama.cpp | build 12375 (`9d25e0014`): `-ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1` |
| Kernel | `active_moe_q.cu`, built with CUDA 12.8 for sm_86 |

Protocol: one warm-up pass, then the median of the runs, with the min and max over the runs. The kernel rows
(3050) are 7 runs, measured for this table with `test_qwen36_gguf.py` and `bench/real_states_bench.py`. The Strata
and llama.cpp rows are still the 3 runs of the earlier session: their min and max are over those 3 runs, and
they were not rerun, because workers do not start the servers. Greedy sampling, thinking off, speculative decoding
off.

- **Decode:** 256 output tokens after a short prompt. Speed is measured from the first to the last token.
- **Prefill:** a prompt of 2,397 tokens (2,396 for llama.cpp, from its own tokenizer count) and 1 output token.
  Speed is prompt tokens divided by the time to the first token. Each server run starts with a unique line,
  so no run can reuse a cached prefix.

## Peak bandwidth of the card

| | GB/s | % of peak |
| --- | ---: | ---: |
| Theoretical peak: 7001 MHz memory clock × 2 transfers × 128-bit bus | 224.0 | 100 |
| Measured: device-to-device copy of 512 MB (read plus write) | 207.5 | 92.6 |

[`bench/bw_peak.py`](bench/bw_peak.py) reads the clock and bus width from the CUDA runtime and runs the copy test.
The copy result is the practical ceiling for a kernel that only streams memory.

## Decode

| | Decode | Min to max over runs | Weight bytes per token | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strata, whole model | **25.9 tok/s** | 25.7 to 25.9 (3 runs) | 2.81 GB | 72.7 GB/s | not applicable, see below |
| llama.cpp, whole model | **25.4 tok/s** | 25.3 to 25.4 (3 runs) | 2.81 GB | 71.3 GB/s | not applicable, see below |
| Kernel, MoE block only, router included | 73.8 tok/s (13.54 ms) | 73.8 to 73.9 (7 runs) | 0.83 GB | 61.4 GB/s | **27.4%** |
| Kernel, MoE block only, kernel alone | 110.3 tok/s (9.06 ms) | 110.3 to 110.4 (7 runs) | 0.75 GB | 82.4 GB/s | **36.8%** |

- **Strata and llama.cpp are level.** The 0.5 tok/s gap is about 2%. An earlier run of the same settings gave
  24.5 and 24.7 tok/s, so run-to-run variation is the same size and the order flipped.
- **Weight bytes per token** come from the GGUF tensor sizes ([`bench/active_bytes.py`](bench/active_bytes.py)):
  0.63 GB for the 8 routed experts of all 40 layers and 2.18 GB for everything else read per token (shared experts,
  attention and linear-attention layers, norms, router and output head).
- **No percentage for the engines:** the model does not fit in 8 GB, so each engine reads part of the weights from
  GPU memory and part from system RAM through the CPU. Their bandwidth is the sum over two memory systems,
  and a percentage of the 3050's peak would not mean anything.
- **Kernel bytes** are the 8 routed experts plus the whole shared expert for each of the 40 layers. The router rows
  also count the fp32 router weights (2 MB per layer), because the torch router reads them on every token.
- **The kernel reaches 37% of peak on its own.** On bf16 weights the same structure reaches 61 to 77% (below).
  The difference is the work of unpacking the quantized rows: each lane decodes 8 weights at a time with scalar
  integer operations. This, not memory bandwidth, limits the quantized kernel now.
- **The router costs a third of the time.** Computing the routes beforehand cuts the token from 13.5 ms to
  9.1 ms. The torch router (matrix-vector product, softmax, top-8) runs as separate small launches between
  kernel calls.

## Prefill

| | Prefill | Min to max over runs | Prompt | Notes |
| --- | ---: | ---: | ---: | --- |
| Strata, whole model | **149 tok/s** | 149.2 to 149.4 (3 runs) | 2,397 tokens | batched prompt processing |
| llama.cpp, whole model | **164 tok/s** | 164.1 to 165.0 (3 runs) | 2,396 tokens | batched prompt processing |
| Kernel, MoE block only, router included | 74.0 tok/s (13.52 ms per token) | 73.95 to 74.01 (7 runs) | 2,397 tokens | one token per call, 27.5% of peak |

- llama.cpp prefills about 10% faster than Strata on this card.
- **The kernel has no batched path.** It takes one token per call, so prefill reads every active expert again for
  each prompt token and runs at its decode speed. The engines process the prompt in batches: each expert's weights
  are read once and used for every token in the batch that was routed to it. That reuse is why their prefill is
  6× their decode, and why bandwidth is not the right measure for batched prefill.
- A batched version of the kernel would group the batch's tokens by expert and read each expert once. It is the
  next item for prefill.

## RTX 3060

Same kernel, same GGUF file, same protocol as the 3050 sections above. The 3060 is GPU 2 on the same host
(`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`), run under `/tmp/krata-gpu2.lock`, with nothing else on that
GPU. Each percentage is of the 3060's own peak. The 3060 numbers come from `test_qwen36_gguf.py` with
`PEAK_GB_S=360.0`, which is the peak measured by `bench/bw_peak.py`.

| | GB/s | % of 3060 peak |
| --- | ---: | ---: |
| Theoretical peak: 7501 MHz memory clock × 2 transfers × 192-bit bus | 360.0 | 100 |
| Measured: device-to-device copy of 512 MB (read plus write) | 331.3 | 92.0 |

Source: [`bench/bw_peak_rtx3060.json`](bench/bw_peak_rtx3060.json).

| Card | Run | Speed | ms per token (40 layers) | Bandwidth | % of own peak |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3050 (peak 224.0 GB/s) | decode, router included | 73.8 tok/s | 13.544 | 61.4 GB/s | 27.4% |
| RTX 3050 | kernel alone | 110.3 tok/s | 9.064 | 82.4 GB/s | 36.8% |
| RTX 3050 | prefill, router included | 74.0 tok/s | 13.519 | 61.5 GB/s | 27.5% |
| **RTX 3060** (peak 360.0 GB/s) | decode, router included | **67.4 tok/s** | **14.846** | **56.0 GB/s** | **15.6%** |
| **RTX 3060** | kernel alone | **132.9 tok/s** | **7.527** | **99.3 GB/s** | **27.6%** |
| **RTX 3060** | prefill, router included | **68.0 tok/s** | **14.712** | **56.5 GB/s** | **15.7%** |

Sources: 3050 from [`bench/kernel_q4.json`](bench/kernel_q4.json) (`decode`, `kernel_only`, `prefill`; 7 runs,
medians, min and max in the JSON), 3060 from [`bench/kernel_q4_rtx3060.json`](bench/kernel_q4_rtx3060.json) (same keys,
3 runs, from the earlier session and not rerun for this table). Log: [`bench/test_qwen36_gguf_rtx3060.log`](bench/test_qwen36_gguf_rtx3060.log).

- **Correct on the 3060:** max relative error 7.08e-07 against the `gguf` dequantizer, on layers 0, 20, 34, 38 and 39.
- **Faster in absolute time, lower share of peak.** The kernel alone takes 7.53 ms per token on the 3060 against
  9.06 ms on the 3050, but the 3060 has 360 GB/s of peak against 224 GB/s. So the kernel reaches 27.6% of the
  3060's peak, against 36.8% of the 3050's. The JSON does not show why the kernel gains less than the peak does.
- **The router takes a bigger share on the 3060.** Router-included decode minus kernel alone is 7.32 ms of 14.85 ms
  on the 3060 (49%), and 4.48 ms of 13.54 ms on the 3050 (33%).
- **Prefill is still decode speed.** The kernel has no batched path, so prefill equals decode within 1%, as on the 3050.
- Real hidden states were not run on the 3060; the real-states section below is the 3050 only.
- The 3060 rows were not rerun in this change, so they have no min and max; the 3050 rows above were.

## Kernel on real hidden states

The synthetic rows above use unit-RMS random inputs. This section runs the same kernel on the MoE-block inputs that a
real prompt produces.

**How the inputs were captured.** llama.cpp build 12375 (commit `9d25e0014`, the build behind the `llama` tool), CPU
backend (`-ngl 0`, no CUDA in that build), on the same Q4_K_XL GGUF file. The prompt is
[`bench/capture/prompt.txt`](bench/capture/prompt.txt), 302 tokens of English prose. The eval-callback example is
replaced by [`bench/capture/dump_moe_inputs.cpp`](bench/capture/dump_moe_inputs.cpp), which writes for every layer:

- `attn_post_norm-<L>`: the MoE block input, the RMS-normed attention output, f32 `[302, 2048]`;
- `ffn_moe_topk-<L>`: the eight expert ids the router chose for each token, i32 `[302, 8]`.

Every token is marked as an output in the batch. Without that, llama.cpp keeps only the last token's rows in the final
layer. [`bench/capture/capture.sh`](bench/capture/capture.sh) builds and runs it; the log is
[`bench/capture/capture.log`](bench/capture/capture.log). The bf16 model is not on the host, so the transformers route
was not used. All 40 layers are in the capture.

**Result on the RTX 3050** ([`bench/real_states_bench.py`](bench/real_states_bench.py), log and JSON:
[`bench/real_states_3050.log`](bench/real_states_3050.log), [`bench/real_states_3050.json`](bench/real_states_3050.json)):

| Check | Result |
| --- | --- |
| Routing: our router (softmax, top-8) picks the same eight experts as llama.cpp | 12,080 of 12,080 token-layer pairs (302 tokens × 40 layers) |
| Correctness, 8 tokens per layer, all 40 layers, against the `gguf` dequantizer | max relative error 3.01e-06 (layer 17). Synthetic inputs: 8.18e-07 |
| Layers 0, 20 and 39 alone | 2.03e-07, 5.54e-07, 2.37e-07 |

| Inputs | Decode, router included | Kernel alone |
| --- | ---: | ---: |
| Real hidden states, 256 tokens per layer, 7 runs | 74.0 tok/s (73.9 to 74.1), 13.51 ms, 61.5 GB/s, 27.5% | 111.1 tok/s (110.8 to 111.1), 9.003 ms, 83.0 GB/s, 37.1% |
| Synthetic (the rows above) | 73.8 tok/s (73.8 to 73.9), 13.54 ms, 61.4 GB/s, 27.4% | 110.3 tok/s (110.3 to 110.4), 9.064 ms, 82.4 GB/s, 36.8% |

- Real sources: [`bench/real_states_3050.json`](bench/real_states_3050.json) for the real rows, and
  [`bench/kernel_q4.json`](bench/kernel_q4.json) for the synthetic rows. Both are 7 runs, measured in the same session.
  Decode uses the first 256 of the 302 captured tokens. Per-layer decode times for layers 0, 20 and 39 are 0.3392,
  0.3371 and 0.3379 ms (`per_layer_ms.decode`).
- The real-states script now uses the shared test library (`moe_testlib.py`). Its routing and error are unchanged, and
  its log is [`bench/real_states_3050.log`](bench/real_states_3050.log).
- Real routing does not change the time. The kernel reads the same eight experts per token either way, and all 40
  layers are on the GPU here. The expert-cache effect that issue #14 mentions is not measured: that needs experts
  held in RAM.
- The 3060 was not run on the captured inputs.

## Kernel on bf16 weights, for comparison

From the earlier runs, on the same card, with real Qwen3.6-35B-A3B bf16 weights (layers 0, 20 and 39) and synthetic
weights of the same shape. These were 3 runs in the earlier session, were not rerun, and have no min and max:

| | Per layer per token | Bandwidth | % of 3050 peak |
| --- | ---: | ---: | ---: |
| Real bf16 weights, router included in the time, expert bytes only | 0.412 ms | 137 GB/s | 61% |
| Synthetic bf16 weights, kernel alone | 0.328 ms | 173 GB/s | 77% |

bf16 rows need no unpacking, so the same kernel gets much closer to the card's bandwidth. A layer's bf16 experts
are 1.6 GB, though, so all 40 layers (64 GB) cannot be on an 8 GB card.

## Correctness

The quantized kernel matches the same MoE math on weights dequantized by the `gguf` package. The largest relative
error is 8.2e-7, on layers 0, 20, 34, 38 and 39 (this table's run; the earlier run gave 7.1e-7 on different random
inputs). Those layers cover every quant type in the file: Q4_K, Q5_K,
Q6_K and Q8_0.

## llama.cpp offload sweep

`--n-cpu-moe N` keeps the experts of N layers on the CPU. One run each, not rerun, so no spread. 30 is the lowest value that fits 8 GB at 4k context
([`bench/llama_sweep.sh`](bench/llama_sweep.sh), [`bench/llama_sweep.txt`](bench/llama_sweep.txt), decode only,
earlier run):

| `--n-cpu-moe` | Decode | GPU memory |
| ---: | ---: | ---: |
| 40 (all experts on the CPU) | 21.1 tok/s | 3.0 GB |
| 34 | 22.9 tok/s | 5.9 GB |
| 30 | 24.7 tok/s | 7.7 GB |
| 29 and lower | out of GPU memory | |

## Strata start-up on 8 GB

Strata did not start at 32k context (out of GPU memory) or at 8k (88 MiB short for the buffers of the experts it
computes on the CPU). It started at 4k context with the `q4_0` KV cache, keeping 4.4 GiB of weights on the GPU.

## Limits of these numbers

- The kernel rows cover the MoE block only. The engines' rows also include the attention and linear-attention
  layers, the output head and sampling.
- The kernel rows assume every layer's experts are on the GPU. They take about 19.5 GB, so each layer was loaded
  and timed on its own and the times were added up.
- The synthetic rows use unit-RMS random hidden states. The real-states section repeats correctness and decode on
  captured inputs of one 302-token prompt, and gives the same timing.
- One card, one host, one model file.

## Reproducing

On the host, with the toolchain from the [writeup](writeup.md#running-it):

```sh
cd kernels/active_moe
python bench/bw_peak.py
python bench/active_bytes.py /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 python test_qwen36_gguf.py   # writes kernel_q4.json

# RTX 3060 (GPU 2): the peak, then the kernel benchmark with that peak
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python bench/bw_peak.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 GGUF=/path/to/...gguf PEAK_GB_S=360.0 OUT=kernel_q4_rtx3060.json python test_qwen36_gguf.py

# Real MoE inputs (CPU capture, then the 3050 benchmark on them)
sh bench/capture/capture.sh /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf /path/to/capture
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CAPTURE=/path/to/capture GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 OUT=real_states_3050.json python bench/real_states_bench.py

strata launch --preset q36-3050 --yes --no-tui
python3 bench/bench_server.py http://127.0.0.1:8090 strata
strata launch --stop --preset q36-3050

llama serve -m /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1 --port 8091
python3 bench/bench_server.py http://127.0.0.1:8091 llama.cpp
```
