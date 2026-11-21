# Prefix reuse for multi-turn chat (issue #106)

Findings and measurements: [`../../prefix_reuse.md`](../../prefix_reuse.md).

| Patch | Files | What it does |
| --- | --- | --- |
| `01-keep-think-blocks.patch` | `terminal/serve/frontend.py` | `STRATA_PRESERVE_THINKING=1` passes `preserve_thinking=True` to the chat template, so a past assistant turn keeps the empty think block the generation prompt wrote. A chat then reuses its held conversation state (turn 3 reads 26 new tokens instead of 373). Off by default. |
| `02-dump-gen-ids.patch` | `terminal/serve/server.py` | Debug: `STRATA_DUMP_GEN_IDS=<file>` appends each `GEN` line (the token ids sent to the engine). Off by default. |

Base: the front end of the combined build (`strata/combined/`, the series ends at `strata-layer-major.patch`). Both patches
apply to a clean `terminal/serve/` of that tree (checked with `git apply --check` on the file versions of the combined repo).
No engine change: `engine/` is not touched.

Apply from the Strata `terminal/` directory (the patch paths are `serve/...`):

    git apply <krata>/kernels/active_moe/strata/prefix-reuse/01-keep-think-blocks.patch
    git apply <krata>/kernels/active_moe/strata/prefix-reuse/02-dump-gen-ids.patch

Run: `sh kernels/active_moe/bench/serve/prefix_run.sh NAME 6 STRATA_PRESERVE_THINKING=1` (see the script header).
