# Expert prediction prefetch (issue #69)

Results and reasoning: [`../../expert_prediction.md`](../../expert_prediction.md).

`strata-expert-prediction.patch` (two files: `engine/src/qwen35/q36_engine.cu` edited, `engine/src/qwen35/q36_prefetch.hpp` new, header only) applies on the tree of
[`../combined/BUILD.md`](../combined/BUILD.md) after `../chat-latency/strata-chat-latency.patch` and `../slot-tuning/strata-slot-tuning.patch`. Build with `../combined/build.sh`
(about 6 minutes from scratch, about 2 minutes for this patch on a built tree). The front-end patch `../prefix-reuse/01-keep-think-blocks.patch` is applied from `terminal/` for the chat probe.
Without `STRATA_Q36_PREFETCH` the engine behaves as before (no thread, no stream, no allocation).

| Variable | Default | Meaning |
| --- | ---: | --- |
| `STRATA_Q36_PREFETCH` | off | `1`: predict each hybrid layer's missed experts and read their weights into the CPU cache during the GPU's attention |
| `STRATA_Q36_PREFETCH_K` | 5 | experts prefetched per layer (top-K of the prediction among the experts without a GPU slot; at most 16) |
| `STRATA_Q36_PREFETCH_THREADS` | 6 | prefetch threads (thread 0 also waits for the prediction) |
| `STRATA_Q36_PREFETCH_CPUS` | 25,26,... | logical CPUs to pin the threads to (default: the hyperthread siblings of pool cores 1 to N on node 0) |
| `STRATA_Q36_PREFETCH_LOAD` | off | plain loads instead of `prefetcht1` instructions (same speed in the screening run) |

The engine prints `strata-q36 PREFETCH: ...` at a clean exit (layer calls, share of missed entries covered by the list, share of 8 KiB chunks touched before the CPU phase began).

Run (same as `../slot-tuning/NOTES.md`, add the variable to the `env`; `COMBINED` is the folder that holds `Strata/`):

    COMBINED=<folder with Strata/> python3 bench/managed.py --gpu 0 --server "env STRATA_Q36_PREFETCH=1 STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 STRATA_PRESERVE_THINKING=1 STRATA_Q36_REBAL_SWAPS=128 STRATA_Q36_REBAL_RR=1 sh strata/combined/run/serve.sh OUT L <binary> 8230 --mtp 1 --expert-vram 4.0 --expert-slots 25" --ready-url http://127.0.0.1:8230/v1/models -- python3 bench/serve/slot_session.py http://127.0.0.1:8230 L chat --out OUT/L.json

`evidence/`: every paired report (`pairs/<kind>-<n>/report.json` with A1, B, A2 run JSON; reliable and unreliable), the screening runs (`sweep/`), the CPU-phase runs (`phase-*`) and `engine-counters.txt`.
