# GPU utilization: what the RTX 3050 can do and what we use

The RTX 3050's compute units, their measured peaks next to TechPowerUp's figures
([source](https://www.techpowerup.com/gpu-specs/geforce-rtx-3050-8-gb.c3858)), how much of each the fused kernel and the
two engines use during decode and prefill, and where the unused units could speed things up.

Kernel numbers are for the merged kernel after PR #37 (int8 `dp4a` path), model `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`.
Raw data: [`bench/compute_peaks.jsonl`](bench/compute_peaks.jsonl), [`bench/kernel_q4.json`](bench/kernel_q4.json),
[`bench/strata.json`](bench/strata.json), [`bench/llama.json`](bench/llama.json).

## Measured peaks

Two kinds of measurement, both on the 3050 (20 SMs), which ran at about 2,030 MHz under load. TechPowerUp's figures
assume the 1,777 MHz boost clock, so the measured instruction peaks are 4 to 14% higher.

- **Instruction peak** ([`bench/compute_peak.cu`](bench/compute_peak.cu)): back-to-back tensor-core `mma.sync`
  instructions with register operands, or independent CUDA-core FMA chains. No memory traffic, so this is the ceiling
  for each unit.
- **Library GEMM** ([`bench/gemm_peak.py`](bench/gemm_peak.py)): cuBLAS and cuSPARSELt through torch 2.11 on large
  square matrices (n = 8,192, FP64 n = 4,096). This is what a well-tuned library gets on real data.

### Tensor cores

| Data type | TechPowerUp | Instruction peak | cuBLAS GEMM |
| --- | ---: | ---: | ---: |
| FP16, FP32 accumulate | 18.20 TFLOPS | 18.9 TFLOPS | 20.4 TFLOPS |
| FP16, FP16 accumulate | not listed | **41.3 TFLOPS** | |
| BF16, FP32 accumulate | 18.20 TFLOPS | 20.7 TFLOPS | 20.4 TFLOPS |
| TF32 | 9.098 TFLOPS | 10.3 TFLOPS | 10.2 TFLOPS |
| INT8 | 72.79 TOPS | 82.6 TOPS | 20.0 TOPS |
| INT4 | 145.6 TOPS | 165.2 TOPS | no library path in torch |
| 2:4 sparse FP16, FP32 accumulate | 2× dense | 41.3 TFLOPS | 18.0 TFLOPS |
| 2:4 sparse INT8 | 2× dense | 165.0 TOPS | not supported by torch's `_int_mm` |
| 2:4 sparse INT4 | 2× dense | 330.0 TOPS | |

- **FP16 with FP16 accumulate runs at twice the FP32-accumulate rate.** GeForce Ampere halves tensor throughput with
  FP32 accumulation. TechPowerUp's 18.2 TFLOPS is that halved rate.
- **cuBLAS INT8 through torch reaches 24% of the INT8 tensor peak** (20.0 of 82.6 TOPS), no faster than FP16. Code
  that needs INT8 tensor speed has to issue `mma` itself or use CUTLASS.
- **torch's 2:4 sparse FP16 is slower than dense FP16** (18.0 vs 20.4 TFLOPS) at this size. The 2× only shows at the
  instruction level.

### CUDA cores

| Operation | TechPowerUp | Instruction peak | cuBLAS GEMM |
| --- | ---: | ---: | ---: |
| FP32 FFMA | 9.098 TFLOPS | 9.9 TFLOPS | 6.3 TFLOPS |
| FP16 HFMA2 (non-tensor) | 9.098 TFLOPS (1:1) | 10.3 TFLOPS | |
| FP64 DFMA | 142.2 GFLOPS (1:64) | 160 GFLOPS | 138 GFLOPS |
| INT8 `dp4a` (4 multiply-adds per instruction) | not listed | 20.6 TOPS | |

Non-tensor FP16 runs at the FP32 rate on this chip, so `half2` math gives no speedup over FP32.

## How much the kernel and the engines use

Operations are counted as 2 per multiply-add over the weights each token reads:
- **MoE block:** 9 experts × 3 × 512 × 2,048 × 40 layers = 2.27 G operations per token, plus 0.04 G for the router.
- **Whole model:** 3.01 G active parameters per token, so 6.02 G operations per token. The count comes from the GGUF.
  Attention over the context is left out, because it is small at these context lengths.

| | Time per token | Achieved | % of `dp4a` peak (20.6) | % of INT8 tensor peak (82.6) | % of FP16 tensor peak (18.9) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kernel decode, kernel alone | 5.63 ms | 0.40 TOPS | 1.95% | 0.49% | |
| Kernel decode, router included | 10.34 ms | 0.22 TOPS | 1.08% | 0.27% | |
| Kernel prefill, router included | 10.33 ms | 0.22 TOPS | 1.08% | 0.27% | |
| Batched prefill (#8), router included, useful operations, 2,397-token pass | 0.485 ms | 4.67 TOPS | 22.7% | 5.7% | |
| Batched prefill (#8), executed INT8 operations (two int8 terms per value) | 0.485 ms | 9.34 TOPS | 45.3% | 11.3% | |
| Strata decode, whole model | 38.7 ms | 0.16 TOPS | | 0.19% | 0.82% |
| Strata prefill, whole model | 6.7 ms | 0.90 TOPS | | 1.09% | 4.76% |
| llama.cpp decode, whole model | 39.4 ms | 0.15 TOPS | | 0.19% | 0.81% |
| llama.cpp prefill, whole model | 6.1 ms | 0.99 TOPS | | 1.20% | 5.23% |

The engines keep most experts on the CPU on this card, so their low percentages measure the CPU side as much as the GPU.

### Why decode cannot use the compute units, and prefill can

**Decode is memory-bound.** At one token per call, each weight byte is used for about 3 operations: 2.27 G operations
over 0.75 GB of quantized weights. At the 224 GB/s memory peak, that caps the MoE block at about 0.68 TOPS. The
kernel alone reaches 0.40 TOPS, 59% of that ceiling. Even at 100% bandwidth, decode would use under 1% of the INT8
tensor peak. For decode, faster math cannot help. Only these help:
- reading fewer bytes;
- reading them at a higher share of the bandwidth;
- turning decode into small batches, so each weight byte serves several tokens.

**Prefill is compute-bound once it is batched.** A 2,397-token prompt sends about 75 tokens to each of the 256
experts (2,397 × 8 / 256). Each weight byte read then serves 75 tokens, about 227 operations per byte. The memory
ceiling rises to about 51 TOPS, above the `dp4a` peak (20.6), so batched prefill is limited by the math units. Only
tensor cores (82.6 TOPS INT8) lift that limit. The batched path (issue #8, `prefill_mma.cu`) runs the INT8 `mma` per
expert: 4.67 TOPS useful and 9.34 TOPS executed over a 2,397-token pass after the tuning of #57, 11.3% of the INT8 peak (7.7%
in PR #56). The per-token kernel still runs prefill at decode speed. The pass takes 1.16 s instead of 15.3 s.

## Units used and not used

| Unit or feature | Used by the kernel | Where |
| --- | --- | --- |
| CUDA cores, INT32 `dp4a` | yes | dot products of quantized rows with int8 activations |
| CUDA cores, FP32 FFMA | yes | bf16 rows, scales and mins, SiLU, reductions |
| SFU (`__expf`) | yes | SiLU |
| Warp shuffles | yes | row reductions |
| Shared memory | yes | the token's activations, the phase A results |
| 16-byte vector loads (`uint4`) | yes | quantized weight rows |
| Cooperative grid barrier | yes | between phase A and phase C |
| Atomics | yes | device-side expert id error flag |
| Router | not in the kernel | torch, cuBLAS FP32 matrix-vector on CUDA cores (issue #6 moves it in) |
| Tensor cores, INT8 / INT4 (`mma` IMMA) | prefill only | `mma.sync.m16n8k16.s8` in `prefill_mma.cu` (#8); decode has none |
| Tensor cores, FP16 / BF16 / TF32 (`mma` HMMA) | **no** | |
| 2:4 structured sparsity (`mma.sp`) | **no** | |
| Asynchronous copies (`cp.async`) | prefill only | 16-byte copies of the weight rows and activation tiles in `prefill_mma.cu` |
| `ldmatrix` | **no** | |
| L2 persistence (access policy window) | **no** | |
| CUDA graphs | **no** (issue #7 adds one to the benchmark) | |
| Non-tensor FP16 (`half2`) | no, and no gain | same rate as FP32 on this chip |
| FP64 | no, and not needed | |

## Where unused units could help

Ordered by expected gain on this card.

### Prefill and other batched work (compute-bound)

1. **INT8 tensor cores for batched prefill (issue #8, done in `prefill_mma.cu`: 11.3% of the INT8 peak after #57, 4.67 TOPS useful).**
   The CUTLASS INT8 GEMM at the same shapes reaches 19 to 36 TOPS (`bench/cutlass_int8_gemm.txt`), so the remaining gap
   is probably the kernel's synchronous phases and low occupancy, not the `mma` instruction (not profiled). Group the
   batch's tokens by expert. For each expert,
   unpack the Q4_K/Q5_K/Q6_K nibbles to int8 in registers (with `prmt`/`lop3`) or in shared memory, and run
   `mma.sync.m16n8k32.s8.s8.s32` against int8-quantized activations. Apply the per-sub-block scale and min after the
   integer accumulate, as the `dp4a` path does today. Ceiling: 82.6 TOPS, 4× the `dp4a` peak. With that, MoE-only
   prefill could reach tens of thousands of tokens per second at full tensor use.
2. **`cp.async` double buffering with `ldmatrix`.** Stream the next expert's weight tiles into shared memory while the
   tensor cores work on the current tile. This is the standard way to keep `mma` fed, and it hides memory latency.
3. **INT4 tensor cores (`m16n8k64`).** Q4_K weights are already 4-bit, so INT4 `mma` could take them with no unpacking,
   at 165 TOPS. It needs 4-bit activations too, since there is no mixed 4-bit × 8-bit `mma`, which costs accuracy.
   Worth a measured accuracy study, not a default.
4. **FP16 tensor cores with FP16 accumulate (41.3 TFLOPS).** This is twice the FP32-accumulate rate, for parts that
   tolerate FP16 sums: for example attention in an integrated engine, or dequantized FP16 weight tiles in prefill.
   Overflow needs checking per layer.

### Decode (memory-bound)

5. **More bytes in flight.** The kernel reaches 59% of peak bandwidth alone, and a plain copy reaches 92.6%. Deeper
   unrolling, `cp.async` prefetch of the next rows, and more independent loads per thread should move it toward 80%+.
6. **Read fewer bytes.** The fp32 router weights are 84 MB of the 831 MB read per token (10%). Storing them as bf16
   halves that, and int8 with a scale cuts it to a quarter. The shared expert's Q8_0 rows could take a smaller format
   if accuracy allows.
7. **Keep hot data in L2 (2 MB on this chip).** An L2 persistence window for the router rows of the current layer, or
   the shared expert, avoids re-reading them. The gain is small here because L2 is small, so measure first.
8. **Turn decode into small batches.** Speculative decoding (Strata's MTP drafter, several tokens per check) and
   parallel requests give the kernel several tokens per expert, so each weight byte serves more than one token. At
   8 tokens per expert, the INT8 `mma` path from item 1 applies, using the tensor-core minimum tile width of 8.
9. **CUDA graphs and the in-kernel router (issues #6, #7).** These remove launch and router gaps between layers: today
   that gap is 4.7 ms of the 10.3 ms per token.

### Not worth pursuing on this card

- **2:4 structured sparsity.** The model's weights are not 2:4 sparse. Pruning them changes the model's outputs and
  needs an accuracy study and probably retraining. torch's sparse path was also slower than dense here.
- **FP64 and non-tensor `half2`.** FP64 has no use in inference. `half2` gives no speedup over FP32 on GA10x.

## Reproducing

```sh
cd kernels/active_moe/bench
nvcc -O3 -std=c++17 -arch=sm_86 -o compute_peak compute_peak.cu
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./compute_peak
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python gemm_peak.py
```
