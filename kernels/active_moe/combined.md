# Combined build: all four patches, and expert slots together with layer-major prefill

Build recipe and patch series: [`strata/combined/BUILD.md`](strata/combined/BUILD.md). Evidence: [`strata/combined/evidence/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/strata/combined/evidence).
All numbers: RTX 3050 (GPU 0), single socket (node 0), Qwen3.6-35B-A3B-UD-Q4_K_XL, `--max-context 4096`, `--mtp 1` unless stated, fast protocol
(1 run, no warm-up), `bench/paired.py` A, B, A with the all-switches-off build of the same binary as A. Prompt sizes are the server's token counts:
`--prefill-tokens 2397` gives 2,862 to 2,864 tokens (the scaling is about 19% low, so the "2,400" of the layer-major notes was about 2,860 real tokens).

## 1. Each switch against the all-off combined build

| Pair | B | Decode A1, B, A2 (tok/s) | Prefill A1, B, A2 (tok/s) | B against mean(A) | Greedy md5 | Drift | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all off (reference, every pair) | | 32.3 to 32.5 | 145.2 to 145.5 | | `23bd6edb` | | |
| `FREE_PACKED=1 --expert-vram 0` | 0 slots | 32.51, 33.12, 32.46 | not run | decode +1.95% | `23bd6edb` (same) | 0.15% | reliable |
| `FREE_PACKED=1` | auto, 18 slots (1.32 GiB) | 32.35, 49.23, 32.44 | not run | decode +52.0% | `954157bf` (differs) | 0.28% | reliable |
| `LAYER_MAJOR=1` | 2,864 tokens | not run | 145.4, 757.1, 145.2 | prefill +421.1% (5.2x) | prompt-greedy `1d47f215` in A and B (same) | 0.14% | reliable |

Each switch does what its own PR measured (+2% with nothing else changed, 32.4 to 49 with slots, 757 here against 753 in PR #96 for layer-major).
All off reproduces 32.4 decode, 145 prefill and md5 `23bd6edb`. Raw: `evidence/p1-freepacked0`, `p2-freepacked-auto`, `p3-layermajor-2397`.

## 2. Slots together with layer-major

Settings: `STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 --mtp 1`, `--expert-vram` from 0 to the engine's maximum. One engine start per
row (`run/sweep.py`, not paired). Decode is tok/s of the 256-token decode prompt as the second request of the session (the slots adapt to a
request's experts; the paired runs also measure after a greedy request); the first (cold) request is in brackets. Prefill is one request per size.

| Slots per layer | Slots GiB | `--expert-vram` | Largest layer-major prompt at 4,096 context | Decode, tok/s (cold) | Prefill at 1,250 tokens | Prefill at 2,865 tokens | Prefill at 3,95x tokens |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0 | 3,956 (all of the context) | 33.25 (33.24) | 359 | 758 | 868 |
| 4 | 0.29 | 1.4 | 3,957 (all) | 38.33 (38.00) | 357 | 753 | 864 |
| 8 | 0.59 | 1.7 | 3,957 (all) | 41.91 (39.22) | 352 | 751 | 866 |
| 12 | 0.88 | 2.0 | 3,959 (all) | 45.93 (40.62) | 351 | 751 | 865 |
| 16 | 1.17 | 2.3 | 3,960 (all) | 48.21 (42.08) | 346 | 749 | 868 |
| 18 (auto) | 1.32 | none | 3,960 (all) | 49.34 (43.30) | 344 | 747 | 867 |
| 20 | 1.46 | 2.6 | 3,957 (all) | 50.22 (43.39) | 344 | 747 | 865 |
| 21 (engine maximum) | 1.54 | 3.0 or more | 3,958 (all) | 51.82 (45.04) | 343 | 747 | 868 |

Answers:

- **Layer-major still runs at 1,024 and 2,400 tokens with slots.** It also runs on every prompt that the 4,096 context allows (about 3,960 tokens),
  at every slot count up to the engine maximum, with no fallback line in any of these runs (`evidence/placement.txt`). At 20 slots with `--max-context 6144`
  a 5,671-token prompt also took the layer-major path (`evidence/s-ctx6144`). The "largest prompt" column is therefore limited by the context, not by VRAM.
  A context of 8,192 does not start on this card (the engine's own check: it needs 0.42 GiB, 0.36 GiB free).
- Why: freeing the packed copies gives back 1.78 GiB; slots use at most 1.54 GiB of that after the 1.10 GiB staging buffers, and the engine keeps a 768 MiB reserve
  when it places slots. The layer-major buffers need 24 KiB per prompt token (about 97 MiB at 3,960 tokens), which fits in the reserve.
- Slots cost layer-major almost nothing: prefill at 2,865 tokens is 758 with 0 slots and 747 with 21 (-1.5%). At 1,250 tokens: 359 to 343.
- Decode rises by about 0.7 to 1 tok/s per slot per layer (75 MiB each). The greedy text changes with slots, as in PR #93 (`3d53dc8e` for 21 slots).

Where the cliff is. The engine cannot give more than 21 slots, so I took free memory away with another process on the same GPU (`--hold`,
a torch allocation whose own context adds to the hold) at 21 slots, and bisected the largest layer-major prompt:

| Memory held by another process (MiB, plus its context) | Largest layer-major prompt | Prompts beyond it |
| ---: | --- | --- |
| 100 | 3,957 (all) | |
| 160 | 3,950 (all) | |
| 240 | 2,810 (2,913 tokens fell back: "33 MiB free") | 145 tok/s, the chunked path |
| 290 | 733 (786 tokens fell back) | 119 to 150 tok/s |

In both rows the held amount and the largest prompt's buffers add up to 306 to 307 MiB (240 + 66, 290 + 17), so the headroom at 21 slots is about 306 MiB. Each extra slot
per layer costs 75 MiB, which is about 3,200 tokens of layer-major limit. Counted that way (computed, not run: the engine refuses
more than 21 slots), 24 slots per layer (1.76 GiB) would leave a limit of about 3,450 tokens and 25 slots (1.83 GiB) about 1,900. Decode at 24 slots was not measured; the slope
above puts it near 54 tok/s, an extrapolation.

**Best setting.** For the highest decode with a layer-major limit of at least 2,400 tokens, and also of at least 3,000 tokens: the engine
maximum, `--expert-vram 3.0` (21 slots per layer, 1.54 GiB), decode 51.8 in the sweep and 50.3 in the paired runs, layer-major on every prompt up to
the context. Both thresholds give the same answer because the limit is the context. About 3 more slots per layer would need the engine's
768 MiB reserve lowered (not done) and would still keep a limit near 3,000.

### Start a server with the best setting

Run from `kernels/active_moe` on the GPU host (GPU 0, node 0). `serve.sh` writes the front-end config (the launch record's model arguments plus
`--kv q4_0 --pool-workers 11`, and the MTP flags because `--mtp 1` is given) and then runs the front end under
`numactl --cpunodebind=0 --membind=0` with `STRATA_NUMA_POOL=0`; the engine inherits that placement. The environment variables reach the engine.

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
    env STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1         sh strata/combined/run/serve.sh ~/krata-work/combined/out/best best         ~/krata-work/combined/Strata/build/strata 8230 --mtp 1 --expert-vram 3.0

The server answers on `http://127.0.0.1:8230/v1` when `http://127.0.0.1:8230/v1/models` responds (about 25 s). To run it for a benchmark, put the same
`env ... sh ...` line after `bench/managed.py --gpu 0 --server "..." --ready-url http://127.0.0.1:8230/v1/models -- <bench command>`, so the GPU lock and the teardown are handled.

## 3. The full combined number (paired, 3 pairs)

A: all off. B: `STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 --mtp 1 --expert-vram 3.0` (21 slots). Prefill prompt 2,862 to 2,864 tokens.
The host load average was 4 to 6 during these runs (other workers on the other socket); every gate was valid.

| Pair | Decode A1, B, A2 | Decode B against A | Prefill A1, B, A2 | Prefill B against A | Drift (decode, prefill) |
| --- | --- | ---: | --- | ---: | --- |
| 1 | 32.51, 50.24, 32.46 | +54.7% | 145.2, 720.6, 145.4 | +396.0% | 0.15%, 0.14% |
| 2 | 32.38, 50.35, 32.27 | +55.8% | 145.2, 718.7, 145.2 | +395.0% | 0.34%, 0.00% |
| 3 (rerun) | 32.50, 50.35, 32.51 | +54.9% | 145.5, 720.4, 145.2 | +395.6% | 0.03%, 0.21% |

Mean of the three: decode 32.44 to 50.31 tok/s (+55.1%), prefill 145.3 to 719.9 tok/s (4.95 times). Greedy md5 of the decode prompt: A `23bd6edb`, B `3d53dc8e`
in all three pairs. The first try of pair 3 was discarded as unreliable (decode drift 3.89%: A2 33.68); its report is kept in `evidence/f3`.

MTP off (`--mtp` not given, same B): decode 28.28 to 43.00 (+52.1%), prefill 148.9 to 824.6 (+453.8%), drift 0.35% and 0.00%, reliable (`evidence/f4-nomtp`).

Prefill with slots is 720 against 757 for layer-major alone (-4.9% at the same prompt size, different sessions of the same build). The sweep shows
a smaller cost (-1.5%) for the same size, so the paired number has a few percent of session noise in it; not separated further.

Progress rows for every pair and every sweep row are in `bench/history.jsonl` (series "alloff", "freepacked0", "freepacked-auto", "layer-major",
"combined-max-slots", "alloff-mtp0", "combined-max-slots-mtp0", "slots+layer-major").

## Not done

- Output quality of the slot placement (issue #94, item 1): token agreement and a perplexity-style score. Only the md5 of one prompt is known to differ.
- The engine's 768 MiB reserve and the cap of 21 slots were not changed. A knob for the reserve would allow about 3 more slots per layer at a layer-major limit near 3,000.
- Slot policy and hit rate per slot count (issue #94, item 2): decode against slot count is measured, hit rate and the replacement policy are not.
- Freeing group A (the GGUF-layout copies, #85) and the router copy: layer-major reads group A, so freeing it conflicts with layer-major.
- The cold first request is slower than the second with slots (43.3 against 49.3 at 18 slots). The paired runs include a greedy request first, so they report the warm number. A single fresh request gets the cold one.
- Layer-major with pictures or several sessions still takes the chunked path (see `layer_major.md`).
