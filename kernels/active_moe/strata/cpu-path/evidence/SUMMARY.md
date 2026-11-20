# Evidence index (issue #59)

`runs/` holds one directory of logs per server start (`bench-*.json` is `bench_server.py` output: 7 runs of 256
decode tokens; `greedy-*.txt` and `greedy2-*.txt` are the two greedy runs of the same server; `engine-*.log` and
`server-*.out` are the engine output; `cfg-*.json` is the launch config). `out-*.log` next to this file has the
`uptime` and `nvidia-smi` clock lines before and after each run.

Greedy output hashes (`md5sum`, first run of each server start unless noted):

| Server start | Binary | Timers | md5 | Decode tok/s |
| --- | --- | --- | --- | ---: |
| base1 | unmodified | off | ff3e53e2df993fdf11a6aeedb891a537 | 26.74 |
| phase1 | timers | on | 3ccdf0e0991ee03f8d8be002ec9631d9 | 26.45 |
| numa1 | first placement attempt | on | 85da18a97a47a1d5e4484dfe2df0e782 | 26.44 |
| numa2p | final patch | on | 23bd6edb1e7edae6a72c78ff8c534fda | 37.87 |
| base2 | unmodified | off | 23bd6edb1e7edae6a72c78ff8c534fda | 24.20 |
| numa2 | final patch | off | 23bd6edb1e7edae6a72c78ff8c534fda | 38.38 |
| base3 | unmodified | off | 23bd6edb1e7edae6a72c78ff8c534fda (both greedy runs) | 24.08 |
| numa3 | final patch | off | 23bd6edb1e7edae6a72c78ff8c534fda (both greedy runs) | 38.38 |
| base4 | unmodified | off | 23bd6edb1e7edae6a72c78ff8c534fda (both greedy runs) | 23.91 |
| numa4 | final patch | off | 23bd6edb1e7edae6a72c78ff8c534fda (both greedy runs) | 38.73 |

Pool NUMA placement of the host expert arena (sampled pages per node, from `strata-q36 placement` lines):

- `runs/engine-numa1.log` (`cudaHostAlloc` arena, first touch by pinned threads): every sampled page on node 1, for example
  `layer arena at 0 MiB: pages by node 0..7 (sampled): 0 29700 0 0 0 0 0 0`.
- `runs/engine-numa2p.log` (pageable arena, first touch by the slices, then `cudaHostRegister`):
  `layer arena at 0 MiB: pages by node 0..7 (sampled): 15032 14668 0 0 0 0 0 0`.
