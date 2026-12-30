# Chat first token: cut-point rule

Results and the reasoning: [`../../chat_latency.md`](../../chat_latency.md).

## Build

1. Combined build as in [`../combined/BUILD.md`](../combined/BUILD.md): `apply.sh` on a Strata 0.1.62 tree at `58ee322`, then `build.sh`.
2. On top of that tree: `git apply strata-chat-latency.patch` (one file, `engine/src/qwen35/q36_engine.cu`, hunk at `process_layer_major`).
   A fresh clone with the series and this patch reproduces the built file byte for byte.

## Run

`run/first_token.py` (stdlib only) against a server started by `bench/managed.py`:

    python3 bench/managed.py --gpu 0 --server "env STRATA_Q36_FREE_PACKED=1 STRATA_Q36_LAYER_MAJOR=1 sh combined/run/serve.sh OUT LABEL ENGINE 8230 --mtp 1 --expert-vram 3.0" \
        --ready-url http://127.0.0.1:8230/v1/models -- python3 run/first_token.py --port 8230 --sizes 1,45,100,337,655,1009 --gen 64

`--sizes` are word counts (about 25 tokens less than the prompt). `--gen N` adds the completion md5 and decode tok/s.
`COMBINED` must point at the folder that holds `Strata/` (`serve.sh` reads `COMBINED/Strata/terminal`).

Evidence: [`evidence/`](https://github.com/hsice-ki/krata/tree/evidence/kernels/active_moe/strata/chat-latency/evidence) (`cut.jsonl` cut sweep, `verify.jsonl` A-B-A, `decode.jsonl` decode check, two timelines).
