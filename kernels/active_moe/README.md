# Fused active-expert MoE decode kernel

One CUDA kernel computes the whole mixture-of-experts (MoE) block of Qwen3.6-35B-A3B for one decode
token. That covers the 8 routed experts and the shared expert: gate and up projections, SiLU·mul,
down projection and the weighted sum. The weights it touches are the model's *active parameters*
for that token in that layer.

The idea comes from the decode megakernels for dense Qwen3 models:
[MegaQwen](https://github.com/Infatoshi/MegaQwen), [qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel)
and [lucebox](https://github.com/Luce-Org/lucebox/tree/main/optimizations/megakernel). Each of them runs a full
decode step as one persistent kernel with grid-wide barriers. Here the same approach is applied to the
MoE block, which none of them handle.

## Results

Measured on an RTX 3050 (8 GB, sm_86, about 224 GB/s peak bandwidth) with real Qwen3.6-35B-A3B weights from
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), bf16. Each layer was checked on 32 tokens.

| Layer | Fused vs fp32 reference | HF bf16 path vs fp32 reference | Fused | HF bf16 MoE block | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.8e-7 | 8.9e-3 | 0.424 ms | 2.132 ms | 5.0x |
| 20 | 9.0e-7 | 2.0e-2 | 0.424 ms | 2.147 ms | 5.1x |
| 39 | 4.4e-7 | 1.0e-2 | 0.412 ms | 2.134 ms | 5.2x |

- Errors are the largest absolute difference divided by the largest output value.
- The fused kernel matches the fp32 reference more closely than the transformers bf16 path does. It
  accumulates in fp32 and keeps the intermediate activations in fp32.
- Both timings include the router: softmax, top-8, renormalize and the shared-expert gate.
- The baseline is the transformers `Qwen3_5MoeSparseMoeBlock` math for one token: a loop of separate bf16
  matmuls per expert. It is not Strata's engine path, which already fuses some steps
  (see [Not done yet](#not-done-yet)).
- With synthetic weights and the router left outside the timing, the kernel alone takes 0.28 to 0.33 ms,
  which is 170 to 200 GB/s. That is close to the card's bandwidth, so the kernel is limited by memory reads.
  The model reads 9 experts × 3 × 512 × 2048 × 2 bytes = 56.6 MB per layer per token.

## Benchmark: Strata, llama.cpp and this kernel on an RTX 3050

All three ran on the same machine and the same card: an RTX 3050 (8 GB, about 240 MB of it held by the desktop)
in a host with two Xeon E5-2650 v4 CPUs (48 threads) and 60 GB of RAM, NVIDIA driver 580.196.07.

**Strata and llama.cpp** served the same file, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (22.9 GB, Unsloth), through
their OpenAI-compatible APIs. [`bench/bench_server.py`](bench/bench_server.py) sends one fixed prompt with
thinking off, greedy sampling and 256 output tokens: one warm-up run, then the median of 3 runs. Decode speed is
measured from the first to the last streamed token. The model does not fit in 8 GB, so both engines keep part of the
routed experts on the GPU and compute the rest on the CPU.

| Engine | Settings | Decode | Time to first token | GPU memory |
| --- | --- | ---: | ---: | ---: |
| Strata 0.2.13.1 (engine 0.1.59), native `strata launch` | preset `q36-3050`: `--family qwen36 --model UD-Q4_K_XL --gpu 0 --context 4k --kv q4_0 --drafting off --mtp off --vision off --parallel 1` | **24.5 tok/s** | 0.50 s | 7.8 GB |
| llama.cpp build 12375 (`9d25e0014`), `llama serve` | `-ngl 99 --n-cpu-moe 30 -c 4096 -fa on --parallel 1` | **24.7 tok/s** | 0.17 s | 7.7 GB |

- Strata and llama.cpp are level on decode on this card. The 0.2 tok/s gap is within run-to-run noise
  (llama.cpp's runs spread from 24.4 to 25.0 tok/s, Strata's from 24.51 to 24.53).
- Strata did not start at 32k or 8k context on the 3050. At 8k it was 88 MiB short of the buffers for the experts it
  computes on the CPU. It started at 4k context with the `q4_0` KV cache, keeping 4.4 GiB of weights on the GPU.
- llama.cpp: `--n-cpu-moe` sets how many layers keep their experts on the CPU. 30 was the lowest value that fit
  ([`bench/llama_sweep.sh`](bench/llama_sweep.sh), raw output in [`bench/llama_sweep.txt`](bench/llama_sweep.txt)):

  | `--n-cpu-moe` | Decode | GPU memory |
  | ---: | ---: | ---: |
  | 40 (all experts on the CPU) | 21.1 tok/s | 3.0 GB |
  | 34 | 22.9 tok/s | 5.9 GB |
  | 30 | 24.7 tok/s | 7.7 GB |
  | 29 and lower | out of GPU memory | |

- Speculative decoding was off in both (Strata's MTP and drafters, llama.cpp draft models), so these are plain
  decode speeds.

### This kernel on the same GGUF file

`active_moe_q.cu` reads the experts of `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` directly, in their GGUF formats. That
file stores the routed gate and up projections as Q4_K (Q5_K in layer 39), the routed down projections as Q5_K (Q6_K in
layers 34, 38 and 39) and the shared expert as Q8_0. The kernel computes the MoE block only: no attention layers,
embedding or sampling. So it cannot produce a whole-model decode speed, and its number is not comparable one to one
with the two engines above.

Settings matched to the server benchmark: the same card, the same file, 256 decode tokens, one warm-up pass, then
the median of 3 passes. The router (softmax, top-8, renormalize, shared-expert gate) is included in every token.
All 40 layers were measured. The 3050 cannot hold all 40 layers of experts at once (about 19.5 GB), so each layer was
loaded on its own and timed, and the per-layer times were added up. Hidden states are synthetic (unit-RMS random).
Script: [`test_qwen36_gguf.py`](test_qwen36_gguf.py), raw output: [`bench/kernel_q4.json`](bench/kernel_q4.json).

| | Per layer per token | 40 layers per token | Tokens/s |
| --- | ---: | ---: | ---: |
| This kernel, Q4_K_XL experts from the GGUF, MoE only, router included | 0.344 ms | 13.8 ms | 72.6 (MoE only) |
| This kernel, bf16 experts, MoE only, router included (layers 0, 20, 39) | 0.41 ms | 16.5 ms | 61 (MoE only) |
| transformers bf16 MoE block, same inputs | 2.09 ms | 83.6 ms | 12 (MoE only) |
| Strata, whole model, experts split between the GPU and the CPU | | 40.8 ms | 24.5 |
| llama.cpp, whole model, experts split between the GPU and the CPU | | 40.5 ms | 24.7 |

- **Correctness on the quantized file:** the kernel matches the same math on weights dequantized by the `gguf`
  package. The largest relative error is 7.1e-7 on layers 0, 20, 34, 38 and 39, which covers every quant type in the
  file (Q4_K, Q5_K, Q6_K, Q8_0).
- **What the 13.8 ms means:** it is the MoE work of one decode token if every layer's experts were on the GPU. Both
  engines do the same MoE work with most experts on the CPU, and also run the attention and linear-attention layers,
  so their 40.5 to 40.8 ms covers more. The kernel's figure is a bound for the MoE part, not a whole-model speed.
- **Where the time goes (layer 0):** the kernel itself takes 0.243 ms on the GPU, which is 70 GB/s for the
  9 active experts' 17 MB of quantized weights. That is a third of what the same kernel reaches on bf16 weights, so
  decoding the quantized rows now limits it, not memory bandwidth. The torch router adds 0.21 ms per call, partly
  overlapped with the kernel. The `ids` range check adds two device-to-host syncs per call.
- **Next steps for speed:** decode the quantized rows with int8 dot products the way llama.cpp's MMVQ does, fuse the
  router into the kernel, and drop the per-call host checks.

## How it works

`active_moe.cu` holds one cooperative kernel with one grid-wide barrier:

1. Every block copies the token's hidden state `x` (2048 values) into shared memory as fp32.
2. **Phase A.** Each warp takes one `(slot, i)` pair. It computes the gate row and the up row against `x`,
   then writes `silu(gate) * up` to an fp32 scratch buffer. Slots 0 to 7 are the routed experts, found
   through `ids` in the full `[256, 1024, 2048]` expert bank, so no weights are copied. Slot 8 is the shared
   expert. That is 9 × 512 = 4608 warp tasks.
3. **`grid.sync()`.** Phase C needs every activation.
4. **Phase C.** Every block loads all 9 × 512 activations into shared memory (18 KB). Each warp then
   produces one output row: `y[j] = Σ_s wts[s] · down_s[j] · act_s`. That is 2048 warp tasks.

Rows are read as `__nv_bfloat162` pairs with fp32 accumulation and a warp shuffle reduction. The grid
is sized as SM count × resident blocks per SM from the occupancy API, so the cooperative launch never
asks for more blocks than can be resident at once. Fixed block counts are the deadlock risk the
dense megakernels have on smaller GPUs.

Inputs follow the Hugging Face tensor layouts without any repacking:

| Argument | Shape | Source tensor |
| --- | --- | --- |
| `x` | `[2048]` bf16 | the MoE block's input (after the post-attention norm) |
| `gu_bank` | `[256, 1024, 2048]` bf16 | `mlp.experts.gate_up_proj` (gate rows first, then up) |
| `dn_bank` | `[256, 2048, 512]` bf16 | `mlp.experts.down_proj` |
| `sh_gu` | `[1024, 2048]` bf16 | `shared_expert.gate_proj` and `up_proj`, concatenated |
| `sh_dn` | `[2048, 512]` bf16 | `shared_expert.down_proj` |
| `ids` | `[8]` int32 | router top-8 expert indices |
| `wts` | `[9]` fp32 | renormalized top-8 weights, then `sigmoid(shared_expert_gate · x)` |

The host side checks dtypes, shapes, contiguity, even `H` and `I`, and the range of `ids`, then launches.

## Files

- `active_moe.cu`: the kernel, launcher and torch binding.
- `load_ext.py`: JIT build with `torch.utils.cpp_extension`. The arch comes from the current GPU.
- `test_active_moe.py`: synthetic weights. Checks correctness against an fp32 reference and times the
  kernel against a per-expert bf16 loop.
- `test_qwen36_real.py`: real weights. Downloads only one layer's MoE tensors (about 1.6 GB per layer)
  from the Hugging Face shards with HTTP range requests, caches them in `~/.cache/qwen36_moe_layers`, runs
  the real router and compares against the transformers MoE block math.
- `active_moe_q.cu`: the same kernel reading GGUF quantized experts (Q4_K, Q5_K, Q6_K, Q8_0) directly.
- `test_qwen36_gguf.py`: runs `active_moe_q.cu` on a local Qwen3.6-35B-A3B GGUF file. Checks it against the
  `gguf` package's dequantizer, then benchmarks all 40 layers. Needs `pip install gguf`. Usage:
  `GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf python test_qwen36_gguf.py`.
- `bench/bench_server.py`: decode benchmark for any OpenAI-compatible server. Usage:
  `python3 bench_server.py http://127.0.0.1:8090 strata`.
- `bench/llama_sweep.sh`: starts `llama serve` with several `--n-cpu-moe` values and benchmarks each one.
- `bench/strata.json`, `bench/llama_sweep.txt`, `bench/kernel_q4.json`: raw results behind the benchmark tables.

## Running it

Requirements: an NVIDIA GPU at sm_75 or newer with at least 4 GB free, PyTorch with CUDA, `nvcc` on
`PATH` or in `CUDA_HOME`, and `ninja`.

```sh
cd kernels/active_moe
python test_active_moe.py                          # synthetic, about 1.5 GB of GPU memory
LAYERS=0,20,39 TOKENS=32 python test_qwen36_real.py # real weights, downloads about 1.6 GB per layer
```

`ACTIVE_MOE_NVCC_FLAGS` passes extra nvcc flags. The test machine needed
`ACTIVE_MOE_NVCC_FLAGS="-allow-unsupported-compiler -I/path/to/pyshim"`, because its gcc 15 is newer
than CUDA 12.8 supports and its Python 3.14 headers expect `x86_64-linux-gnu/python3.14/pyconfig.h`
on the include path. There, the build used gcc 14 from conda-forge as the host compiler.

## Not done yet

- **Not wired into the Strata engine.** In Strata's engine (`engine/src/qwen35/q36_engine.cu`), the MoE
  step is the router (`native_router.cu`), expert grouping (`k_group`, `k_route_*`), quantized expert
  GEMMs and the combine with the shared expert (`shared_expert.cu`, `native_moe.cu`). This kernel would
  replace that chain for decode steps whose experts are all on the GPU.
- **Some quant types only, and only experts on the GPU.** `active_moe_q.cu` reads Q4_K, Q5_K, Q6_K and Q8_0,
  which covers the UD-Q4_K_XL file. Other files Strata offers use more types (IQ2/IQ3 for Qwen3.8-Flash-Next,
  Q8_0 throughout for Qwen3.6 Q8_0). On a small card most experts stay in system RAM, so an integration also needs
  a path for the experts that are not on the GPU.
- **One token at a time.** Batched decode and drafter verification send several tokens. Their expert
  sets overlap, so a batched version would read each expert once for several tokens.
- **The router runs outside the kernel.** Fusing softmax and top-8 would remove one more launch and
  the host round trip.
- **Not tuned.** Occupancy is queried on every call. The id range check costs a device-to-host sync.
  Rows are read with 4-byte loads, so 16-byte loads and prefetching are the next things to try.
- **Synthetic hidden states.** The real-weights test uses unit-RMS random inputs, because real
  activations would need every earlier layer. The routing, weights and math are the real model's.
- **Tested on one GPU.** Only the RTX 3050 so far. The RTX 3060 on the same host was in use by a Strata
  container during testing.
