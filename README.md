# krata

## Kernels

- [`kernels/active_moe`](kernels/active_moe/README.md): one fused CUDA kernel for the Qwen3.6-35B-A3B
  MoE decode step (8 routed experts plus the shared expert). Matches the transformers math on real model weights and
  runs about 5x faster than the transformers bf16 MoE block on an RTX 3050.
