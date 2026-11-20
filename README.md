# krata

## Kernels

- [`kernels/active_moe`](kernels/active_moe/writeup.md): one fused CUDA kernel for the Qwen3.6-35B-A3B
  MoE decode step (8 routed experts plus the shared expert), in bf16 and on GGUF quantized experts. Matches the
  reference math on real model weights. [Results](kernels/active_moe/results.md): prefill and decode on an RTX 3050,
  bandwidth as a percentage of peak, compared with Strata and llama.cpp. [GPU utilization](kernels/active_moe/gpu_utilization.md): measured tensor-core and CUDA-core peaks, how much of each the kernel uses, and where the unused units could help.
