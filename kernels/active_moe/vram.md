# VRAM budget audit on the RTX 3050

Scope: where the 8 GB of the 3050 go in the Strata engine, which freeing options work, and what one GB of spare VRAM is worth
spent on resident expert layers. Host: `gpu-host`, GPU 0 (3050), single CPU socket only (NUMA node 0, 11 pool workers,
single-socket rule). Model Qwen3.6-35B-A3B-UD-Q4_K_XL, 4096 context, `--kv q4_0` (ignored by this engine), `--mtp 1`.
Evidence: [`bench/vram/evidence/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/bench/vram/evidence), scripts: [`bench/vram/run/`](bench/vram/run/).

## Build

Own tree `~/krata-work/vram-audit/Strata` (58ee322 copy of the shared tree; the shared tree was not edited):

1. `strata/cpu-path/strata-cpu-path.patch` (the NUMA first-touch baseline, see [cpu_path.md](cpu_path.md)).
2. `strata/strata-active-moe.patch` (carries the `STRATA_Q36_GPU_EXPERT_LAYERS` split code). Its hunk for the host arena
   size in `place_experts` conflicts with step 1. That one hunk was applied by hand: the loop now skips the resident layers
   (`if (!all_res(li)) host += ...`). Everything else applied with offsets.
3. `strata/vram/strata-vram-trace.patch`: env-gated checkpoints (`STRATA_VRAM_TRACE=1` prints `cudaMemGetInfo` used MiB at
   start, weights loaded, engine init, experts placed, warmed up). No output change without the variable.

Binary `strata-audit` = 1 + 2 + 3. The baseline is the same binary with `STRATA_Q36_GPU_EXPERT_LAYERS` unset (every run
here also had `STRATA_VRAM_TRACE=1`, which only prints). The split code runs only when that variable is set, and the baseline greedy text (md5 `23bd6edb`, both greedy runs of every baseline) is the
same as the earlier NUMA-patched rows, so the extra patch is inert for this config. A build from step 1 alone was not made.

Node-0 wrapper: `numactl --cpunodebind=0 --membind=0 env STRATA_NUMA_POOL=0 strata-audit ...`
([`bench/vram/run/numa0.sh`](bench/vram/run/numa0.sh)), with `--pool-workers 11` (the engine warns that 12 workers on 12
cores share bandwidth and recommends 11).

## 1. Where the VRAM goes (Strata, measured)

Total 8192 MiB. Columns are MiB, from `nvidia-smi` and the `STRATA_VRAM_TRACE` checkpoints (`cudaMemGetInfo`, all processes).
Run `f-n0-base` (no residency), same numbers in the other runs within 20 MiB.

| Item | MiB | How it was measured |
| --- | ---: | --- |
| Desktop and other GPU clients (ptyxis, Docker GPU process, Xorg) | 264 | `nvidia-smi` before the engine starts, idle host |
| CUDA context (created on the first CUDA call) | 160 | checkpoint `start` (424) minus 264 |
| Weights, 753 tensors, MTP block included | 5,000 | `weights loaded` minus `start` (the log line says 4.40 GiB of tensors, 4,506 MiB; the 494 MiB difference is not split further) |
| Engine buffers: KV cache at 4k, prompt activations, attention scores (256 MB), MTP scratch | 1,110 | `engine init` minus `weights loaded`; not split further |
| Expert placement: two prompt staging buffers (0.55 GiB each) and hybrid buffers | 1,196 | `experts placed` minus `engine init`; staging is 1.10 GiB of it |
| Warm-up allocations (prompt chunk, decode step) | 20 | `warmed up` minus `experts placed` |
| Free at the end | 442 | `nvidia-smi`: 8192 minus 7750 used. The engine keeps 256 MB of it on purpose (`small_reserve`) |

Check: 264 + 160 + 5,000 + 1,110 + 1,196 + 20 + 442 = 8,192.

The engine's own use is 7,486 MiB (context, weights, buffers, expert placement, warm-up). What limits spare VRAM is the
1.27 GiB left after the base buffers, and each resident layer takes 0.45 GiB of it.

Per engine: llama.cpp was not audited in this pass (no startup log taken). Its numbers from earlier rows (`--n-cpu-moe 30`,
7.7 GB used) are not re-measured here.

Not separated: the MTP block (inside the 5,000 MiB weights line), the KV cache from the other engine buffers. The engine has no
checkpoint between them. `--max-context` and MTP-off startups would separate them; those were not run (lock time).

Static sizes from the GGUF header (`bench/vram/gguf_sizes.py`, no GPU): `token_embd.weight` 515.3 MiB and `output.weight`
515.3 MiB, both Q8_0, both on the GPU in the engine.

## 2. Freeing options

| Option | Frees | Status | Decode effect | Prefill effect |
| --- | ---: | --- | --- | --- |
| Prompt staging 2 to 1 buffer (split mode, `n_stage = 1`) | 0.55 GiB | measured, inside the N=1 and N=2 runs | none on its own (decode does not stream experts) | part of the -1.4% in N=2 |
| Attention scores buffer 256 MB to 32 MB | 224 MB | measured, applied when resident layers need the room | none (the buffer is prompt attention only, `att_s`) | included above |
| KV cache, `q4_0` | 0 | not changed: this engine ignores `--kv q4_0` for this family | n/a | n/a |
| MTP block off | part of 5,000 MiB (size not separated) | not run as a freeing option: MTP gives about +16% decode (earlier rows) | loses the MTP gain | n/a |
| Desktop session (Xorg, ptyxis, Docker GPU) | 264 MiB | not touched; left running | n/a | n/a |
| `token_embd` to host memory (Q8_0, 515 MiB, row gather per token) | 515 MiB | not implemented | expected small, not measured | n/a |
| `output.weight` to host memory (Q8_0, 515 MiB) | 515 MiB | not implemented | a matvec over 248k rows per token on the CPU; not measured | n/a |

The two measured options only pay when the freed VRAM is spent on resident layers (section 3).

## 3. Spend: resident expert layers (`STRATA_Q36_GPU_EXPERT_LAYERS`)

Decode tok/s, 256 tokens, MTP 1, node 0, 11 pool workers. Full protocol: 7 runs, greedy twice. Screening: 1 warm-up and 3
runs, decode only (owner protocol of 2026-11-20).

| Run | Layers in VRAM | VRAM for them | Decode tok/s (min to max) | Gain vs base (same session) | Prefill tok/s | Greedy md5 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| base, full, run 1 | 0 | 0 | 32.22 (32.18 to 32.23) | 0 | 145.8 | `23bd6edb` |
| N=2, full | 2 | 0.91 GiB | 34.33 (34.26 to 34.34) | +6.4% | 143.7 | `30c703a3` (both runs) |
| base, full, run 2 (repeat, after N=2) | 0 | 0 | 32.41 (32.37 to 32.43) | | 145.8 | `23bd6edb` |
| base, screening | 0 | 0 | 32.50 (32.44 to 32.50) | 0 | not run | |
| N=1, screening | 1 | 0.45 GiB | 33.48 (33.45 to 33.51) | +3.0% | not run | |
| N=2, screening | 2 | 0.91 GiB | 34.72 (34.68 to 34.75) | +6.8% | not run | |
| N=3 | 3 | about 1.35 GiB | does not start: "1988 MiB needed, 1640 MiB free" | | | |

Base drift in one session: 32.22 to 32.41 (0.6%). The N=2 gain is 2.1 tok/s over the mean base of 32.3 (full protocol).

Gain per GB, from the measured token times:
- N=1: 1000/32.50 minus 1000/33.48 = 0.90 ms per token for 0.45 GiB, 2.0 ms per GiB.
- N=2 (full): 1000/32.31 minus 1000/34.33 = 1.82 ms per token for 0.91 GiB, 2.0 ms per GiB.

So one resident layer saves about 0.9 ms per token on this host with one socket. The earlier estimate of 0.88 ms per layer
was for the old CPU path, and the 0.33 ms per CPU layer in [cpu_path.md](cpu_path.md) was measured on both sockets. On one socket
the CPU path costs more per layer, so a resident layer is worth more here.

Prefill drops by 1.4% at N=2 (143.7 against 145.8), from the single staging buffer and the smaller scores buffer.

Why N=3 does not start: after the weights, context and buffers, 1640 MiB are free. N=3 needs 1988 MiB for the hybrid buffers and
the three layers. The shortfall is 348 MiB. Moving `token_embd` (515 MiB) to host memory would cover it. That is the next freeing
option; it was not implemented in this task.

Greedy text changes with resident layers (N=1 earlier, N=2 here). The output stays coherent (same first sentence, then a
different continuation). Both N=2 greedy runs match each other.

## 4. Decision against the 3% rule

The rule in the task: stop and report if no option gains more than 3% decode. N=2 gives +6.4% in the full protocol and
+6.8% in screening. N=1 gives +3.0% in screening, at the limit. So the resident-layer option passes and the run continues to the
report. No hot-expert set was started; the issue asks for it only after a measured per-GB gain, and that gain is now known.

## 5. Not done, and why

- llama.cpp VRAM audit (startup log): not run. It is a tool here, not a benchmark, so it does not change any number above.
- MTP block and KV cache sizes: not separated (no checkpoint between them, no MTP-off or 2k-context startup).
- `token_embd` and `output.weight` to host memory: not implemented. The output head would need a CPU matvec of 515 MiB per token,
  which is a large cost; it was not measured.
- Desktop session: left running (owner consent needed).
- Dual-socket runs (the NUMA baseline of 44.97 tok/s with MTP 1, earlier session): superseded by the single-socket rule and not
  logged as progress rows.
- Lock contention: most attempts waited on other workers' jobs. The queue retried until it got the lock (`run/retry.sh`).
  Failed lock attempts before a run started: sc-n0 twice, sc-n2 four times, f-n0-base twice (each 120 s wait). Listed in
  `bench/vram/evidence/runs/queue2.log`.

## 6. What is in the 5,000 MiB of weights

Measured with the allocation trace (`strata/vram/strata-vram-trace.patch`, `STRATA_VRAM_TRACE=1`): every `cudaMalloc` in `load()` is logged
with its size, the device memory it added (`cudaMemGetInfo` before and after), its call site and its tensor name. One start, MTP 1, 11 workers.
Table from `bench/vram/alloc_table.py` on [`evidence/load-alloc-trace.txt`](https://github.com/hsice-ki/krata/blob/evidence/kernels/active_moe/strata/gpu-weights/evidence/load-alloc-trace.txt).

| Role | Tensors | Requested MiB | Device MiB | Read in decode | Read in prefill | Class |
| --- | ---: | ---: | ---: | --- | --- | --- |
| A. GGUF-layout copy of a Q8_0 matrix that has a packed twin (attn_qkv, attn_gate, ssm_out, attn_q, attn_output, eh_proj, output.weight) | 114 | 1,824.3 | 1,974 | no (decode uses the twin) | yes (dequantized) | prefill-only |
| B. Packed decode copy of the same matrices (`STRATA_Q8_PACKED`, on by default) | 114 | 1,824.3 | 1,974 | yes (MMVQ, MTP verify) | no | decode-only, duplicate of A |
| C. GGUF-layout Q8_0 without a twin (shared expert, attn_k, attn_v) | 145 | 154.1 | 288 | yes | yes | needed |
| E. token_embd.weight (Q8_0) | 1 | 515.3 | 516 | yes | yes | needed |
| F. router, f32 | 41 | 82.0 | 82 | no (fused gate uses router_ext) | yes | needed; first 256 rows of router_ext (see below) |
| F'. router_ext: router plus shared-gate row, f32 | 41 | 82.3 | 164 | yes | no | needed for decode |
| G. norms, SSM f32, biases | 329 | 19.8 | 2 | yes | yes | needed |
| Rounding: device memory of 2 MiB granularity | | | 498 | | | removable (one slab) |
| **Total** | **785** | **4,502.1** | **5,000.0** | | | equals the checkpoint delta, residual 0.00 MiB |

Answer to the question in the issue: the extra is group B, the packed decode copies (1.93 GiB of device memory, 1.78 GiB of data), plus 498 MiB of
allocation rounding (the "494 MiB"). Group B is a second copy, and it is for decode: the prompt path reads group A. No large tensor is widened
(the router is f32 in the file, the BF16 tensors are small). The MTP block's experts are placed after load, not in it, and the engine's buffers
(1,110 MiB) and the placement (1,196 MiB) are outside this table.

Decode and prefill use per group (`q36_engine.cu`): decode `mm` and `mmq` call `native_mmvq`, which takes the packed twin when one is registered
(`native_q8_0_mmvq`); prompt chunks of more than 8 tokens call `gemm.native` on the GGUF-layout blocks (`apply`). So A is prefill-only while its twin
exists, and B is decode-only.

### Freeing group B (`STRATA_Q36_FREE_PACKED=1`, default off)

The switch gives the packed copies back before the expert placement, so the VRAM goes to the expert slots or the resident layers. Measured in
section 3 terms (paired, reliable, node 0, details in [`strata/gpu-weights/NOTES.md`](strata/gpu-weights/NOTES.md)):

| Variant | Decode tok/s, A mean to B | Prefill tok/s, A mean to B | Greedy text |
| --- | ---: | ---: | --- |
| packed freed, placement pinned at 0 slots (`--expert-vram 0`) | 32.53 to 33.24 (+2.2%) | 145.8 to 145.7 (-0.1%) | identical |
| packed freed, auto: 18 of 256 experts per layer in VRAM (1.32 GiB) | 32.34 to 49.33 (+52.5%) | 145.9 to 144.5 (-1.0%) | changes |
| packed freed, 5 layers fully resident (2.27 GiB), `STRATA_Q36_GPU_EXPERT_LAYERS=5` | 32.47 to 37.73 (+16.2%) | 145.8 to 155.4 (+6.6%) | changes |

Per GiB, the expert slots on every layer gave far more than five resident layers. Both change the expert split and so the greedy text (the
requirement "greedy output identical" holds only for the pinned variant). Start time is unchanged (25 to 26 s). Group A stays: freeing it needs
a re-upload before every prompt or a packed prompt kernel, neither done.

### Next freeing options from this table (not done)

- Allocation rounding, 498 MiB: one slab with exact offsets for the small and mid-size tensors.
- Router copy, 82 MiB: point the prompt path at `router_ext` (same first 256 rows; not tested).

## Files

- `bench/vram/run/job.sh`: one serve, greedy, bench (full or `SCREEN=1`), nvidia-smi probes before, after load and after the bench.
- `bench/vram/run/retry.sh`, `bench/vram/run/numa0.sh`: lock retry and node-0 wrapper.
- `bench/vram/bench_screen.py`: screening benchmark (1 warm-up, 3 runs, decode only), uses `kernels/active_moe/bench/bench_server.py`.
- `bench/vram/greedy.py`: greedy completion, copied from the cpu-path work.
- `bench/vram/gguf_sizes.py`: tensor sizes from the GGUF header.
- `kernels/active_moe/strata/vram/strata-vram-trace.patch`: the trace checkpoints and the per-allocation lines of `load()`.
- `bench/vram/evidence/`: bench JSON, probes, engine and server logs, greedy text and md5s.
- `bench/vram/alloc_table.py`: the section 6 table from a traced engine log.
- `bench/bench_greedy.py`: `paired.py` bench command that also records the greedy md5.
- `kernels/active_moe/strata/gpu-weights/`: the `STRATA_Q36_FREE_PACKED` patch, its notes and the evidence of section 6.
