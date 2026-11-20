# Strata integration design for the fused active-MoE kernel

Issue #10. This is a design note only. Nothing was built or run. Strata was read at `~/megakernels/Strata` on
`runner-MS-7C91` (read only). Paths below are relative to `engine/src/`. Each line number was opened and checked.

## 1. Decode call sequence today (one token, all experts resident)

`Engine::layer()` (`qwen35/q36_engine.cu:1996`) runs on one stream, `st` (`q36_engine.cu:1158`). For T = 1 the MoE block is:

1. Attention residual and post norm: `k_add_rms_q` through `add_rms_post` (`q36_engine.cu:2117`, `1790-1812`). It writes
   `x += y`, `h = rms(x) * post_norm`, and `xq` = q8_1 image of `h`. Sets `xq_post` (`1803`).
2. Router logits: `f32mm(L.router_ext, h -> logits_r)`, 257 rows. Row 256 is the shared expert's gate (`2122-2123`).
3. Top-8 and grouping in one launch: `route_group` calls `q36k::k_route_group<HY>` (`1911-1921`). It only runs when
   T <= 8, 256 experts, top-8 (`1914`). It writes `ids`, `ewts`, `grp_ptr`, `grp_start`, `n_groups`, `ent_dst`, `ent_tok`.
   Its kernel is in `qwen35/q36_kernels.cuh:306-313`. The fallback is `native_router_topk` (`2130`) and `group_entries` (`1935`).
4. Expert GEMMs: `K::native_expert_grouped` (`2208-2209`, defined at `kernels/cuda/iq_kernels.cu:6494`). It reads `xq`
   (no second quantize, `2207`). It runs gate and up, SwiGLU, q8_1 of H, then down, and writes `eparts` (one row per entry).
5. Shared expert: `shared_gu` (`2214`, `1814`) or `apply` gate and up plus `native_swiglu_quantize_q8_1` (`2215-2217`),
   then `mmq(L.sh_down)` into `sy` (`2219`).
6. Shared gate: already in the step 2 product, so the separate `f32mm` at `2226` is skipped (`ext`).
7. Combine: `moe_end` (`2229`, `1956-1981`) calls `q36k::k_moe_out_small` (`1969`, `q36_kernels.cuh:226`). It adds
   `sum(w * eparts) + sigmoid(sgate) * sy` to `x`, then writes `h = rms(x) * wn` and the next layer's `xq`.

The decode forward is captured as one CUDA graph: `graph_run` (`2523-2534`) at `2608`. Graphs are off with
`--no-token-graph` (`3899`) and in hybrid placement (`3049`). This path has no host sync. The copy stream `cst` (`1290`)
is used only in hybrid mode. The decode path takes the `else` branch at `2205` because `T > kGemmT` (`kGemmT = 8`, `1679`) is false.

## 2. Where the fused call goes and what it touches

**Insertion point:** the `else` branch at `q36_engine.cu:2205-2210`, plus the shared expert (`2212-2225`). The
smallest option (A) replaces steps 4 and 5 above with one launch. That launch writes the 8 routed down outputs
(`eparts`) and the shared down output (`sy`). The existing `moe_end` (`2229`) then does the combine and the next norm
unchanged. Option B moves the combine into the kernel too. That means reimplementing `k_moe_out_small`'s residual and norm
epilogue, which is more risk for little gain.

**Reads (option A):**
- `h` or `xq`: see the numerics risk below.
- `ids` (int32 [T*8]) and `ewts` (float [T*8]) from `k_route_group`.
- Routed expert bytes: `L.blobs` with `L.stride` bytes per expert (`q36_engine.cu:861-862`).
- Shared expert: `L.sh_gate`, `L.sh_up`, `L.sh_down` (`Mat`, `q36_engine.cu:840-844`, `858`). Type 8 (Q8_0).

**Writes:** `eparts` and `sy`. The combine weights come from `ewts` and `sigmoid(logits_r[256])`, applied by `k_moe_out_small`.
Option A does not need to apply the sigmoid itself.

**Expert layout: GGUF row layout, no repack (default path).**
- `native_expert_layout`: `gu_row = iq_row_bytes(gu_type)`, `up_off = n_ff * gu_row`, `down_off = 2 * up_off`
  (`kernels/cuda/iq_kernels.cu:5492-5510`).
- `expert_blob` is three `memcpy`s of the GGUF expert tensors (`q36_engine.cu:1129-1133`). The source pointers come
  from the mapped file (`1095-1097`).
- Each layer's blob is the expert count times `stride`, where `stride` is `L.bytes` rounded up (`1094`). The copy to
  VRAM is `blobs + e * stride` (`3029-3031`, `3100-3102`).
- The krata kernel reads the same layout. Its `expert_stride` is bytes between experts (`active_moe_q.cu:27`), and it
  supports types 8, 12, 13, 14 (`active_moe_q.cu:3`, `18`). Those are the types in the UD-Q4_K_XL file (`results.md`).
- The file header says experts are "repacked at load" (`q36_engine.cu:6-7`). That comment is stale for the default path.
- Real repacks exist only in optional modes: the nibble layout (`iq_kernels.cu:5512-5520`, `STRATA_EXPERT_NIBBLE`), and
  packed Q8_0 decode copies (`q36_engine.cu:1022-1033`). The packed copies are for dense Q8_0 matrices, not routed
  experts. `Mat.d` still points to the GGUF blocks (`841`).

**Numerics mismatch (important):** Strata's expert dot products take a q8_1 input (`xq`). The krata kernel takes fp32
`x` (`active_moe_q.cu:37`, `179`). Results will not match Strata bitwise. Greedy tokens may differ. Validation must use
logits and top-1 agreement, not exact equality.

## 3. GPU-resident vs CPU experts today, and the residency map (for #11)

Decided once at load in `place_experts` (`q36_engine.cu:2954`):
- **All resident:** when the whole expert set fits (`3023`), every layer gets `blobs` for all experts and
  `n_slots = n_expert` (`3026-3034`). `lhy(li)` is then false (`1276-1280`), and decode uses the path in section 1.
- **MTP-only hybrid:** main layers all resident, MTP block partly on the CPU (`3006-3022`).
- **Hybrid:** `S = slot_bytes / per_slot` slots per layer (`3057`). Experts live in pinned host memory (`hblobs`,
  `3107-3110`). The first `S` experts start in slots, with `slot_of` as the identity (`3117-3123`). `slot_of_d` is on the
  device (`3125-3126`). Slots are rebalanced from routing counts (`rebalance`, `2453-2470`). `STRATA_Q36_FIXED_SLOTS`
  turns this off (`2454`).

In hybrid decode, `k_route_group<true>` maps experts to slots (`1916`). `moe_hybrid_gpu` (`2379`) runs the GPU share, and
`moe_hybrid_cpu` (`2393`) runs the CPU share, merged by `k_merge_cpu` (defined at `q36_engine.cu:432`, called at `2444`).

**Map for the kernel (feeds #11):** pass `slot_of_d` (int32, -1 when off GPU), `L.blobs`, and `L.stride`, as
`k_route_group<true>` does. For #10 the gate `!lhy(li)` guarantees an identity map, so the same arguments work. Caveat:
rebalance rewrites `slot_of` between tokens (`2453`). Graphs capture pointers, not values, so this should be safe. It is
not tested.

## 4. Env flag

Strata's engine flags use the `STRATA_Q36_*` prefix (e.g. `STRATA_Q36_NO_EXT` at `2122`, `STRATA_Q36_VERIFY` at `1692`).
They are read once into a `static const bool`. There are two forms:
- Opt-out by presence: `getenv(...) == nullptr` (`STRATA_Q36_NO_MMQ` `1400`, `STRATA_Q36_OLD_KERNELS` `1691`).
- Opt-in by value: `v[0] == '1'` (`STRATA_EXPERT_V2`, `iq_kernels.cu:6518`).

**Proposed flag:** `STRATA_Q36_ACTIVE_MOE=1`. It is opt-in, default off, read with the `'1'` form. Gate conditions:
T == 1, not verify, `!lhy(li)`, and the layer's shape matches the kernel (256 experts, top-8, hidden 2048, expert FF 512).
The mtp block is excluded until it is validated (see section 5).

## 5. Risks

- **CUDA graph capture:** the decode forward is captured (`2608`). The krata kernel is a cooperative launch with one
  `grid.sync()` (`active_moe_q.cu:207` sizes the grid). Capture of a cooperative launch is not verified. Test with
  graphs on and `--no-token-graph`, and compare outputs.
- **Streams:** everything is on `st`. No new stream is needed. Hybrid copy stream `cst` is excluded by the gate.
- **MTP drafter:** the draft path calls the same `layer()` (`forward_mtp`, `2291`, `2301`) with the MTP block, which
  can be hybrid (`1278`). Verify windows call `forward(..., verify=true)` (`2892`). Both must be excluded at first.
  Drafter numerics feed acceptance, so a numeric change could alter acceptance. The results preset runs with
  `--mtp off`, so the drafter is off in the measured setup.
- **Numerics:** see section 2. Results will differ slightly from the default path.
- **Multi-GPU:** none in `q36_engine.cu` (no `cudaSetDevice`). `--gpu` is applied before start (`3901`). A split would
  need a per-device launch. Not present.
- **Fallback:** with the flag off, the default path must stay byte-identical. The flag check must be the only change on it.

## 6. Prototype plan (smallest measurable step first)

1. **No Strata build, krata only (first, measurable):** on the cached layers in `~/.cache/qwen36_moe_layers`, measure
   the error of the fp32-input kernel against (a) the GGUF fp32 reference and (b) a q8_1-quantized input emulation of
   Strata's path. This bounds how far Strata's outputs can move. Run it under `flock /tmp/krata-gpu0.lock`.
2. **Needs coordinator approval:** a patched copy of Strata in `~/krata-work/strata-integration-design/`, with the
   gated branch at `q36_engine.cu:2205`. Check that flag-off output is identical to the unpatched build. Then time decode
   with the flag on and off, graphs on, same prompt, GPU 0. This is the first real speed number for #10.
3. Add `slot_of_d` (section 3) for the hybrid case. This is #11.
4. Drafter and multi-GPU are out of scope until steps 1 to 3 pass.

Speed context: `results.md` gives the kernel at 9.4 ms per token for the MoE block of 40 layers without the router.
Strata decodes at 25.9 tok/s (about 38.6 ms per token, derived). Strata's own MoE share is not measured here, so the
possible gain is unknown until Strata is profiled.

## Could not determine

- Strata's per-token MoE time (no profile was run, and no GPU was used).
- Whether a cooperative launch captures in Strata's graph.
- Where `STRATA_Q36_CPU_POOL` is defined. `remote_experts.cpp` is not referenced by `q36_engine.cu`, so it is not in
  this path. Its contents were not read.
- Whether `ids` are expert ids or slot ids in hybrid mode. Only read by eye, not traced.
- Whether `native_moe.cu`, `shared_expert.cu` or `router_top10.cu` run on the decode path. The decode path calls
  `k_moe_out_small` and `k_route_group`, not those files. Other engines were not surveyed.
- Qwen3.6 expert FF size. The 512 figure comes from the writeup's `[256, 1024, 2048]` bank shape, not from the header.
