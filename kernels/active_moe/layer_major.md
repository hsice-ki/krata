# Layer-major prompt: stream each layer's experts once per prompt (issue #84)

Question: the prefill profile ([`prefill_profile.md`](prefill_profile.md)) says a 2,397-token prompt streams all routed
experts once per 512-token chunk: 5 chunks, 98 GB over PCIe, 16 s, with the copy engine busy 99.8% of it. Does a
layer-major order (each layer's experts streamed once, all chunks run through that layer before the next layer) fix
that, and does it fit in VRAM?

Answer: yes for the copy. Measured on our build, one session, node 0, RTX 3050: a 2,397-token prompt prefills at
753 tok/s against 145 tok/s chunked (5.2x), greedy text identical, decode unchanged. The switch is
`STRATA_Q36_LAYER_MAJOR=1`, default off.

Patch and build: [`strata/layer-major/`](strata/layer-major/) (patch, `NOTES.md`, run scripts).

## 1. Design

### What the chunked path does (Strata 0.1.62 + cpu-path + fast-load, `engine/src/qwen35/q36_engine.cu`)

- `process()` loops over chunks of `tmax` (512) tokens. For each chunk it calls `forward(T, pos, ...)`, which runs all 40
  layers over the chunk, then the MTP block over the chunk (with `--mtp 1`).
- Inside `layer()` the MoE of a hybrid layer (`lhy(li)`: not all 256 experts in VRAM, true for this card) calls
  `stream_take(li)` and `stream_done()`. `stream_begin()` / `stream_kick()` copy the layer's experts into one of two
  staging buffers (`stage[2]`, 0.55 GiB each) with a double-buffered event pipeline. So every chunk copies every hybrid
  layer's experts: 40 x 486.6 MB = 19.5 GB per chunk.
- Attention, GDN (linear attention) state, and KV are per layer and per cell. They already persist across chunks
  (`S[l]`, `conv[l]`, `kc[l]`, `vc[l]`). They do not need changing for layer-major.

### What layer-major changes

Loop order becomes: for each layer, for each chunk. Only the loop and the state between layers change.

- `Engine::process_layer_major(toks, n)` (new, about 110 lines in `q36_engine.cu`):
  1. Embedding and layer-0 norm for every chunk. Results go to two prompt-sized buffers: `X` (residual stream) and `Hx`
     (normed input of the current layer).
  2. `stream_begin` once for all hybrid layers of the model.
  3. For each layer `l`: `stream_take(l)` once (waits for the layer's copy), then `lm_inner = true`, then for each chunk:
     copy that chunk's `X` and `Hx` into the working buffers `x` and `h`, call the unchanged `layer()` with that chunk's
     position, copy `x` and `h` back (or, for the last layer, copy `hmain` into `HM`). Then `lm_inner = false` and one
     `stream_done()`. The layer's staged copy is therefore used by all its chunks and reused by no other layer.
  4. Head: logits and the greedy pick of the last position, as `forward()` does.
  5. MTP block (when `mtp_d > 0`): one pass per chunk after the main model, seeded from `HM` exactly as `process()`
     seeds it (the previous position's hidden, then rows 0 .. T-2 of the chunk).
  6. `hlast` = the last position's hidden, `pos += n`, `rebalance()` as at the end of `process()`.
- `stream_take` / `stream_done` check `lm_inner`: inside a layer's chunk passes they return the staged buffer without
  waiting or advancing. Outside, behaviour is unchanged.
- `xq_ready` / `xq_post` (q8_1 images carried from one layer to the next) are reset before each layer call. They only
  cover T <= 8, and the chunk order is no longer "all layers of one chunk".
- The serve path (`Serve::request`) calls `process_layer_major` when `STRATA_Q36_LAYER_MAJOR=1`, the request is
  single-session (no other slot decoding), it has no pictures, and it has more than one fresh token. A return of -1
  (buffer allocation failed) falls back to `process()`. It prints one `PP` line at the end.

### State and buffers

| Buffer | Size | Lifetime | Note |
| --- | --- | --- | --- |
| `X` residual, `Hx` normed input | 2 x n x 2048 x 4 B | one prompt | allocated per request with `cudaMalloc`, freed at the end |
| `HM` final normed hidden (MTP seeds) | n x 2048 x 4 B | one prompt | |
| chunk buffers (`x`, `h`, `hmain`, `qkv`, `att_s`, ...) | as now, `tmax` = 512 | engine | unchanged |
| expert staging `stage[2]` | 2 x 0.55 GiB | engine | unchanged; one layer's experts are in one buffer for its whole pass |
| attention scores `att_s` / `att_p16` | 256 MB + 128 MB | engine | unchanged, per chunk; still bounded by chunk x context |
| GDN state, KV cache | as now | session | unchanged |

Per-token cost of the new buffers: 3 x 2048 x 4 B = 24 KiB. At the engine's context limit of 4,096 tokens that is 96 MiB.

### Does a whole prompt fit per layer in VRAM?

- Working buffers for a whole prompt, all layers' activations at once: no need. The layer-major order keeps only the
  inter-layer state for the whole prompt (24 KiB per token), and it runs the layer on one 512-token chunk at a time. So
  there is no per-layer whole-prompt activation buffer, and the chunk-sized buffers stay as they are.
- The whole-prompt inter-layer state fits: 96 MiB at 4,096 tokens. The engine reported 1.27 GiB free after its
  buffers (`strata-q36: context 4096 cells, prompt chunk 512, MTP block loaded, 1.27 GiB of VRAM free`). The
  allocation is attempted per request and falls back to the chunked path if it fails.
- Largest prompt: the engine's context, 4,096 tokens. The arithmetic says it fits; 4,096 was not run on the
  layer-major path (the largest run was 2,859 tokens), so that is untested.
- Chunks inside a layer: not needed for the copy. Only if the 96 MiB ever fails would the inter-layer state need to
  shrink, by keeping it on the host and copying each chunk in and out. That was not built.

## 2. PCIe bytes per prompt

- Chunked: every hybrid layer streams once per chunk. 2,397 tokens = 5 chunks, 98 GB (profile, nsys). 2,859 tokens = 6
  chunks: 6 x 19.5 GB = 117 GB (derived from the same 19.5 GB per chunk).
- Layer-major: once per prompt, 19.5 GB (derived: 40 hybrid layers x 486.6 MB, the same staged copies).
- Measured by nsys here: no. The PCIe bytes are derived from the per-chunk figure in the profile and the layer count,
  not counted in this run. The engine does not log transfer bytes.
- Cross-check, not a measurement: 19.5 GB at the measured 6.14 GB/s is 3.2 s. The layer-major 2,397-token prefill
  takes 2,397 / 753 = 3.2 s, so the run is again copy-bound, on one copy of the experts.

## 3. Results

Single session, node 0, RTX 3050 (GPU 0), `--mtp 1 --pool-workers 11 --kv q4_0 --max-context 4096`, under
`bench/managed.py`, `bench/paired.py` with the fast protocol (1 run per test, no warm-up). A = chunked (env unset),
B = layer-major (`STRATA_Q36_LAYER_MAJOR=1`), order A1, B, A2. Log: `strata/layer-major/`, host `out/pair-*`.

| Prompt tokens (requested) | Chunked A1 / A2, tok/s | Layer-major B, tok/s | B vs mean(A) | Drift (A1 vs A2) | Verdict |
| ---: | ---: | ---: | ---: | ---: | --- |
| 256 | 112.40 / 111.70 | 111.50 | -0.49% | 0.62% | reliable (one chunk: same work) |
| 1,024 | 127.10 / 126.70 | 357.30 | +181.6% | 0.31% | reliable |
| 2,397 | 145.30 / 145.20 | 753.20 | +418.6% | 0.07% | reliable |

Decode (256 tokens, `--decode-only` pair): chunked 32.38 / 32.33, layer-major 32.49, +0.42%, drift 0.15%, reliable.
The decode path is not changed by the switch; the difference is inside the drift.

Greedy check (`strata/layer-major/run/greedy_prefill.py`, same text on both servers, 64 tokens, temperature 0):
prompt 2,847 tokens. Chunked and layer-major give the same completion, md5 `1d47f215…`. The layer-major log line
`strata-q36: layer-major prompt: 2847 tokens in 6 chunks of 512` shows the path ran. Only one greedy text was compared
(2,847 tokens, with MTP on). The 256 and 1,024 prompts were not compared on greedy text.

Load: the protocol asks for a 1-minute load under 2. The 2,397 pair was run without a load check before it. The 1,024
and 256 pairs ended at a 1-minute load of 4.36 (other workers on the host). Their drifts (0.31% and 0.62%) are inside
the 2% limit, and the 2,397 gap (5.2x) is far outside any load effect, but the small-prompt numbers are indicative.

Speed model: chunked time = ceil(n / 512) x 3.2 s. Predicted 3.2 s (256), 6.4 s (1,024), 16.0 s (2,397) matches the
profile. Layer-major: about 3.2 s copy plus the GPU kernel time that is not overlapped. Measured: 2,397 / 753 = 3.2 s.
For 1,024 tokens, layer-major is 1,024 / 357 = 2.9 s, so the expert copy is not the only cost at this size.

## 4. What is not done

- Serve-path wiring is env-gated and narrow: single session, no other slot decoding, no pictures, more than one fresh
  token. It is not used by the batch path (`--batch`), by vision requests, or by the `--tokens` / `--bench-pp` paths.
- Cancellation: `process_layer_major` cannot stop between chunks. A cancel is seen after the whole prompt is read.
- Progress: one `PP` line at the end instead of one per chunk. The batch path's between-chunk decode windows
  (`read_windows`) are not run on this path.
- `process()`'s chunk-by-chunk path still runs unchanged when the switch is off, and for every request that does not
  meet the gate above.
- Measured PCIe bytes: not counted with nsys (section 2 is derived).
- Prompts of 4,096 tokens and the 8,000-token prompt from the profile: not run on this path.
- The MTP block still streams its own experts once per chunk pass in the MTP loop (a one-layer copy per chunk). It is
  not moved to a single pass. Its share is one layer of 40 copies per chunk, about 0.5 GB per chunk, not measured.
- Overlap of copy and compute across layers (double buffer already kicks the next layer): kept as it was; not measured
  separately.
- No ruff or pytest changes: this is a C++ engine patch. The Python run scripts are checked with the repo's ruff config
  (see the PR).

## 5. Files

- Patch: [`strata/layer-major/strata-layer-major.patch`](strata/layer-major/strata-layer-major.patch) (against cpu-path
  + fast-load at 58ee322; only `engine/src/qwen35/q36_engine.cu` changes).
- Build and run: [`strata/layer-major/NOTES.md`](strata/layer-major/NOTES.md), [`strata/layer-major/run/`](strata/layer-major/run/).
- Raw data: on the GPU host under `~/krata-work/layer-major-prefill/out/` (`pair-*/report.json`, `pair-*.log`, engine
  logs in `*-A/`, `*-B/`). Copied to the repo: the report JSON files and engine logs (see the PR).
