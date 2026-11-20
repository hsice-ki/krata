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
- **bf16 weights only.** Strata runs GGUF quantized experts (IQ2/IQ3/Q4) and keeps most of them in system
  RAM. A real integration needs the dequantization inside the `dot_row` loads, plus a path for experts
  that are not on the GPU.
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
