1795205280.327307418 [strata] 2026-11-20 15:08:00 engine started: /home/runner/krata-work/vram-audit/bin/strata-n0 --serve --native /home/runner/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --max-context 4096 --prefill auto --kv q4_0 --mtp 1 --pool-workers 11
1795205281.079203289 strata-q36: ignoring --kv q4_0 (not an option of this engine)
1795205284.636103090 strata-q36: /home/runner/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf: 753 tensors (layout checked), 4.40 GiB on the GPU in 3.6 s (the routed experts are placed after the engine's buffers)
1795205286.182492997 strata-q36: prompt experts on the fused int8 kernels
1795205286.192080900 strata-q36: context 4096 cells, prompt chunk 512, MTP block loaded, 1.27 GiB of VRAM free
1795205286.197900182 strata cpu pool: NUMA pool off (STRATA_NUMA_POOL=0): 2 NUMA nodes found, the pool runs as before
1795205318.201552077 strata-q36: hybrid experts: 0 of 256 per layer in VRAM (0.00 GiB), all 18.75 GiB in pinned host memory, the rest of a batch of <= 128 rows on 12 CPU threads, bigger prompt chunks streamed (1.10 GiB staging); 32.0 s
1795205321.832908481 strata-q36: warmed up in 3.6 s (one prompt chunk, a decode step, a speculative step)
1795205330.717627382 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 720 ms (77.8 tok/s), 256 generated in 7825 ms (32.7 tok/s), drafts accepted 107 of 149 (length)
1795205339.376917404 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 708 ms (79.1 tok/s), 256 generated in 7820 ms (32.7 tok/s), drafts accepted 107 of 149 (length)
1795205355.819581563 strata serve: session 0: prompt 2399 tokens = 0 reused + 2399 read in 16433 ms (146.0 tok/s), 1 generated in 0 ms (76746.0 tok/s), drafts accepted 0 of 0 (length)
