# Slot policy tuning (issues #94 and #99)

Results: [`../../slot_tuning.md`](../../slot_tuning.md).

`strata-slot-tuning.patch` (one file, `engine/src/qwen35/q36_engine.cu`) applies on the tree of [`../combined/BUILD.md`](../combined/BUILD.md) after
`../chat-latency/strata-chat-latency.patch`. Build with `../combined/build.sh` (about 6 minutes). Without the environment variables below the engine behaves as before.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `STRATA_Q36_REBAL_SWAPS` | 8 | slot replacements per rebalance over all layers (decode and verify rows) |
| `STRATA_Q36_REBAL_EVERY` | 32 | positions between rebalances |
| `STRATA_Q36_REBAL_RR` | off | each decode rebalance starts at the layer after the last one served (no starving of late layers) |

Best: `STRATA_Q36_REBAL_SWAPS=128 STRATA_Q36_REBAL_RR=1 --expert-vram 4.0 --expert-slots 25`.

Run (under `bench/managed.py`, front end from `strata/prefix-reuse/01-keep-think-blocks.patch` for `STRATA_PRESERVE_THINKING=1`):

    COMBINED=<folder with Strata/> python3 bench/managed.py --gpu 0 --server "env STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 STRATA_PRESERVE_THINKING=1 STRATA_Q36_REBAL_SWAPS=128 STRATA_Q36_REBAL_RR=1 sh strata/combined/run/serve.sh OUT L <binary> 8230 --mtp 1 --expert-vram 4.0 --expert-slots 25" --ready-url http://127.0.0.1:8230/v1/models -- python3 bench/serve/slot_session.py http://127.0.0.1:8230 L chat --out OUT/L.json
