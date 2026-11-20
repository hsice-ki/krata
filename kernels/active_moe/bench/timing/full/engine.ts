1795204896.977511984 [strata] 2026-11-20 15:01:36 engine started: /home/runner/krata-work/vram-audit/bin/strata-n0 --serve --native /home/runner/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --max-context 4096 --prefill auto --kv q4_0 --mtp 1 --pool-workers 11
1795204897.759849745 strata-q36: ignoring --kv q4_0 (not an option of this engine)
1795204900.326433101 strata-q36: /home/runner/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf: 753 tensors (layout checked), 4.40 GiB on the GPU in 2.6 s (the routed experts are placed after the engine's buffers)
1795204901.861919235 strata-q36: prompt experts on the fused int8 kernels
1795204901.869663654 strata-q36: context 4096 cells, prompt chunk 512, MTP block loaded, 1.27 GiB of VRAM free
1795204901.876074636 strata cpu pool: NUMA pool off (STRATA_NUMA_POOL=0): 2 NUMA nodes found, the pool runs as before
1795204927.448270647 strata-q36: hybrid experts: 0 of 256 per layer in VRAM (0.00 GiB), all 18.75 GiB in pinned host memory, the rest of a batch of <= 128 rows on 12 CPU threads, bigger prompt chunks streamed (1.10 GiB staging); 25.6 s
1795204931.080975835 strata-q36: warmed up in 3.6 s (one prompt chunk, a decode step, a speculative step)
1795204940.463357568 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 757 ms (74.0 tok/s), 256 generated in 7876 ms (32.5 tok/s), drafts accepted 107 of 149 (length)
1795204949.180720851 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 745 ms (75.2 tok/s), 256 generated in 7854 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795204957.893022875 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 744 ms (75.3 tok/s), 256 generated in 7852 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795204966.504913309 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 754 ms (74.3 tok/s), 256 generated in 7853 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795204975.111421351 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 751 ms (74.6 tok/s), 256 generated in 7852 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795204983.728621163 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 755 ms (74.1 tok/s), 256 generated in 7857 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795204992.346715088 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 756 ms (74.1 tok/s), 256 generated in 7858 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795205000.959857222 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 754 ms (74.2 tok/s), 256 generated in 7855 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795205009.576668938 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 754 ms (74.3 tok/s), 256 generated in 7859 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795205018.191837292 strata serve: session 0: prompt 56 tokens = 0 reused + 56 read in 756 ms (74.1 tok/s), 256 generated in 7855 ms (32.6 tok/s), drafts accepted 107 of 149 (length)
1795205034.610202084 strata serve: session 0: prompt 2395 tokens = 0 reused + 2395 read in 16408 ms (146.0 tok/s), 1 generated in 0 ms (76068.8 tok/s), drafts accepted 0 of 0 (length)
1795205051.028999289 strata serve: session 0: prompt 2395 tokens = 0 reused + 2395 read in 16409 ms (146.0 tok/s), 1 generated in 0 ms (69343.3 tok/s), drafts accepted 0 of 0 (length)
1795205067.445718927 strata serve: session 0: prompt 2398 tokens = 0 reused + 2398 read in 16408 ms (146.2 tok/s), 1 generated in 0 ms (69367.4 tok/s), drafts accepted 0 of 0 (length)
1795205083.873816203 strata serve: session 0: prompt 2397 tokens = 0 reused + 2397 read in 16410 ms (146.1 tok/s), 1 generated in 0 ms (75204.9 tok/s), drafts accepted 0 of 0 (length)
1795205100.290871287 strata serve: session 0: prompt 2398 tokens = 0 reused + 2398 read in 16409 ms (146.1 tok/s), 1 generated in 0 ms (77663.9 tok/s), drafts accepted 0 of 0 (length)
1795205116.708703915 strata serve: session 0: prompt 2395 tokens = 0 reused + 2395 read in 16409 ms (146.0 tok/s), 1 generated in 0 ms (74195.0 tok/s), drafts accepted 0 of 0 (length)
1795205133.126935976 strata serve: session 0: prompt 2395 tokens = 0 reused + 2395 read in 16409 ms (146.0 tok/s), 1 generated in 0 ms (43421.6 tok/s), drafts accepted 0 of 0 (length)
1795205149.544802125 strata serve: session 0: prompt 2396 tokens = 0 reused + 2396 read in 16408 ms (146.0 tok/s), 1 generated in 0 ms (80218.2 tok/s), drafts accepted 0 of 0 (length)
