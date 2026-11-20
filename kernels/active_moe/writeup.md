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

Full prefill and decode numbers, bandwidth as a percentage of the card's peak, and the comparison with Strata and
llama.cpp are in [results.md](results.md). In short, on an RTX 3050 with `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`:

- **Correct:** the quantized kernel matches the `gguf` dequantizer to a relative error of 7.1e-7. The bf16 kernel
  matches an fp32 reference to under 1e-6 on real weights, closer than the transformers bf16 path (1e-2).
- **Decode, MoE block only:** 13.7 ms per token for all 40 layers with the router, 9.4 ms without it. That is
  27% and 35% of the card's 224 GB/s peak. The bf16 kernel reaches 61 to 77%, so unpacking the quantized rows is
  the current limit.
- **Prefill:** the kernel handles one token per call, so prefill runs at its decode speed. Strata (149 tok/s) and
  llama.cpp (164 tok/s) batch the prompt.
- **Whole model, for reference:** Strata 25.9 tok/s and llama.cpp 25.4 tok/s decode, with most experts on the CPU.
  The kernel does not run a whole model yet.

## How it works

`moe_common.cuh` holds one cooperative kernel with one grid-wide barrier, for both bf16 and GGUF experts.
`active_moe.cu` is the single pybind module that includes it. `load_ext.py` builds that one `.so`.

1. Every block copies the token's hidden state `x` (2048 fp32 values) into shared memory.
2. **Phase A.** Each warp takes one `(slot, i)` pair. It computes the gate row and the up row against `x`,
   then writes `silu(gate) * up` to an fp32 scratch buffer. Slots 0 to 7 are the routed experts, found
   through `ids` in the full `[256, 1024, 2048]` expert bank, so no weights are copied. Slot 8 is the shared
   expert. That is 9 × 512 = 4608 warp tasks.
3. **`grid.sync()`.** Phase C needs every activation.
4. **Phase C.** Every block loads all 9 × 512 activations into shared memory (18 KB). Each warp then
   produces one output row: `y[j] = Σ_s wts[s] · down_s[j] · act_s`. That is 2048 warp tasks.

Each matrix is a `Mat` (base pointer, expert stride, row stride, format id). Each row is dotted by a
warp-wide `row_dot`, which dispatches on the format id through `visit_format`. That is the one table of
formats: `Bf16Fmt` (ggml type 30, pairs of bf16 values read as `__nv_bfloat162`), and the GGUF block formats
`Q8_0Fmt` (8), `Q4_KFmt` and `Q5_KFmt` (12, 13), `Q6_KFmt` (14), and the IQ formats in `iq_formats.cuh` (`IQ2_XSFmt` 17,
`IQ3_XXSFmt` 18, `IQ3_SFmt` 21). Each format declares its `type`, `bytes`
and `elems` per block, and the quantized ones a `dot8` for 8 weights. The host sizes a bank and
allows its type through the same `visit_format`, so adding a format is one struct and one case in that table.
`moe_fused` is a template on `IQ`. The Q instantiation (`IQ = false`) is the kernel for bf16 and the four Q types.
The IQ instantiation adds the three IQ types, and the host uses it only when a bank holds one. The IQ types spill
registers (128 with spill, against 102 without), so keeping them out of the Q kernel keeps the Q timings unchanged.

Weights reach the kernel through `Bank` objects, which the host checks in C++:

- `Bank(data, type, rows, cols)` takes a contiguous CUDA tensor, the ggml type id and the per-expert shape.
  It checks the type, `cols` against the block size, 16-byte alignment and that the bytes hold whole experts.
  `split_rows(n)` returns two views of one tensor. For bf16 that makes gate and up two views of the
  `gate_up_proj` tensor, with no copy.
- `forward(x, routed, shared, ids, wts)` takes `routed` and `shared` as `(gate, up, down)` tuples of banks.
  The launcher checks that all six banks agree on `H`, `I` and `E`, that `ids` is 1-D with `K >= 1` and holds
  indices below `E`, that `wts` has `K+1` entries, and that the shared-memory size fits the device. Then it
  allocates, sizes shared memory, queries occupancy and launches. Its errors name `K` and `I`.

The grid is sized as SM count × resident blocks per SM from the occupancy API, so the cooperative launch never
asks for more blocks than can be resident at once. Fixed block counts are the deadlock risk the
dense megakernels have on smaller GPUs.

Inputs follow the Hugging Face and GGUF tensor layouts without any repacking:

| Argument | Shape | Source tensor |
| --- | --- | --- |
| `x` | `[2048]` fp32 | the MoE block's input (after the post-attention norm), bf16 values converted exactly |
| `routed` | `(gate, up, down)` banks | bf16: `mlp.experts.gate_up_proj` `[256, 1024, 2048]` split into two `[256, 512, 2048]` views, and `mlp.experts.down_proj` `[256, 2048, 512]`. GGUF: `ffn_{gate,up,down}_exps` |
| `shared` | `(gate, up, down)` banks | bf16: `shared_expert.gate_proj`, `up_proj` `[512, 2048]`, `down_proj` `[2048, 512]`. GGUF: `ffn_{gate,up,down}_shexp` |
| `ids` | `[8]` int32 | router top-8 expert indices |
| `wts` | `[9]` fp32 | renormalized top-8 weights, then `sigmoid(shared_expert_gate · x)` |

The bf16 and GGUF experts use the same call. A bf16 bank has type `ext.BF16` (30). A GGUF bank has the type id
of its tensor (`ext.Q4_K`, `ext.Q5_K`, `ext.Q6_K` or `ext.Q8_0`). `test_rejects.py` shows the messages for K = 0,
2-D `ids`, an oversized `I` and an unknown type.

## Files

- `moe_common.cuh`: the kernel, the format table, `Bank`, and the launcher. Shared by every row format.
- `iq_formats.cuh`: the IQ2_XS, IQ3_XXS and IQ3_S formats, with the ggml grid tables (copied from `ggml-common.h`).
- `test_iq_formats.py`: the seven types and one mixed case against `gguf` and a port of ggml's IQ3 dequantizer.
- `active_moe.cu`: the one pybind module (`Bank`, `forward`, the type ids). Includes `moe_common.cuh`.
- `load_ext.py`: JIT build of `active_moe.cu` with `torch.utils.cpp_extension`. The arch comes from the current GPU.
- `test_rejects.py`: checks that K = 0, 2-D `ids`, an oversized `I` and an unknown type are rejected with a message.
- `test_active_moe.py`: synthetic weights. Checks correctness against an fp32 reference and times the
  kernel against a per-expert bf16 loop.
- `test_qwen36_real.py`: real weights. Downloads only one layer's MoE tensors (about 1.6 GB per layer)
  from the Hugging Face shards with HTTP range requests, caches them in `~/.cache/qwen36_moe_layers`, runs
  the real router and compares against the transformers MoE block math.
- The GGUF path is the same kernel reading quantized experts (Q4_K, Q5_K, Q6_K, Q8_0) directly, with `ffn_*_exps` banks.
- `test_qwen36_gguf.py`: runs the kernel on a local Qwen3.6-35B-A3B GGUF file. Checks it against the
  `gguf` package's dequantizer, then benchmarks decode, prefill and the kernel alone for all 40 layers.
  Needs `pip install gguf`. Usage:
  `GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf PEAK_GB_S=224 python test_qwen36_gguf.py`.
- `results.md`: every benchmark result, with bandwidth as a percentage of the card's peak.
- `bench/bench_server.py`: prefill and decode benchmark for any OpenAI-compatible server. Usage:
  `python3 bench_server.py http://127.0.0.1:8090 strata`. The fast protocol is
  `--runs 1 --no-warmup --decode-only` (or without `--decode-only` for prefill too); `--prefill-tokens N` scales the prompt
  (a 512-token probe is only valid for changes that do not touch the prompt chunk loop), `--out FILE` also writes the JSON.
- `bench/hostgate.py`, `test_hostgate.py`: idle-host gate. Counts every process outside our own tree (descendants of the
  caller and processes carrying `KRATA_RUN_ID`) and reports foreign CPU (total must stay under 150% of one core) and
  foreign GPU compute apps (the desktop's Xorg, gnome-shell, ptyxis and Docker Desktop are ignored). Records uptime, node 0
  free memory and GPU clocks. `python bench/hostgate.py` prints the JSON and exits 1 when the host is not valid.
- `bench/paired.py`, `test_paired.py`: paired A/B runner on top of `managed.py`. Baseline, variant, baseline (A1, B, A2) in
  one GPU lock, host gate before A1 and after A2, drift and difference report, pair marked UNRELIABLE on drift above 2% or
  an invalid gate, `--log` for progress rows. Example:
  `python bench/paired.py --baseline "<engine A>" --variant "<engine B>" --ready-url http://127.0.0.1:8130/v1/models --label-a mtp1 --label-b mtp0 --decode-only --log`.
  Evidence of the first run: [`bench/paired/2026-11-20-mtp1-vs-mtp0/`](bench/paired/2026-11-20-mtp1-vs-mtp0/).
- `bench/llama_sweep.sh`: starts `llama serve` with several `--n-cpu-moe` values and benchmarks each one.
- `bench/progress.py`, `bench/history.jsonl`: the progress log behind the Progress tables at the top of `results.md`.
  Every benchmark that changes a number appends one row (`python bench/progress.py add series=... change=... commit=... scope=whole|moe decode_tok_s=... `) and the tables regenerate with the change against the previous
  row and a regression flag (more than 2% worse). The goal is whole-model decode and prefill speed of `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` on the RTX 3050.
- `bench/managed.py`, `test_managed.py`: runs a server and a benchmark under one owner that always cleans up (own sessions,
  sub-reaper plus environment marker, SIGTERM then SIGKILL, lock released only after teardown, `--timeline` for per-phase
  times, `--reap` for orphans). Use it for every benchmark that starts a server:
  `python bench/managed.py --gpu 0 --server "<engine command>" --ready-url http://127.0.0.1:8130/v1/models -- python bench/bench_server.py ...`
- `bench/bw_peak.py`: the GPU's theoretical peak bandwidth and its measured copy bandwidth.
- `bench/active_bytes.py`: weight bytes one decode token reads from a GGUF file.
- `bench/*.json`, `bench/llama_sweep.txt`: raw results behind [results.md](results.md).

## Running it

Requirements: an NVIDIA GPU at sm_75 or newer with at least 4 GB free, and Docker with the NVIDIA container
runtime. The image is the reproducible way to run. The host setup below is the fallback.

### Docker (recommended)

`Dockerfile` starts from `nvidia/cuda:12.8.1-devel-ubuntu24.04` (nvcc 12.8, gcc 13, Python 3.12) and installs
`torch==2.11.0` from the cu128 wheel index, `gguf==0.19.0`, `numpy==2.5.5` and `ninja==1.13.2`. Nothing is
compiled at build time. The two extensions are built on first use by `load_ext.py`, for the arch of the GPU
that is visible at run time.

```sh
cd kernels/active_moe
docker build -t krata-active-moe .
docker run --rm --gpus "device=0" -e CUDA_DEVICE_ORDER=PCI_BUS_ID krata-active-moe
```

The default command runs `test_active_moe.py`. To keep the built extensions between runs, mount a volume at the
torch extension cache: `-v krata-torch-ext:/root/.cache/torch_extensions`.

To run the GGUF test, mount the model read-only and point `GGUF` at it:

```sh
docker run --rm --gpus "device=0" -v ~/models:/models:ro \
  -e GGUF=/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -e PEAK_GB_S=224 \
  krata-active-moe python test_qwen36_gguf.py
```

If `--gpus` is not supported by the Docker setup, use `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0` instead.

### Host (fallback)

Requirements: PyTorch with CUDA, `nvcc` on `PATH` or in `CUDA_HOME`, and `ninja`.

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
- **Some quant types only, and only experts on the GPU.** The kernel reads Q4_K, Q5_K, Q6_K, Q8_0 and the IQ2_XS,
  IQ3_XXS and IQ3_S types, which cover the UD-Q4_K_XL file and the IQ2/IQ3 packs. The IQ types are checked on random
  valid blocks only, since no local GGUF has IQ2_XS or IQ3_XXS expert tensors, and their kernel time is not measured.
  The local Qwen3.8 IQ2_XS pack also has IQ2_XXS, IQ2_S, IQ4_XS, IQ4_NL and a type id 42 that gguf does not know,
  and the kernel rejects all of them. The Qwen3.6 Q8_0 file needs only Q8_0. On a small card most experts stay in
  system RAM, so an integration also needs a path for the experts that are not on the GPU.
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
