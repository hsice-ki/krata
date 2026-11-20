"""Shared JIT loader for the fused active-MoE kernel (one module, active_moe.cu, for bf16 and GGUF experts)."""
import os
import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_ext():
    major, minor = torch.cuda.get_device_capability()
    flags = [f"-arch=sm_{major}{minor}", "-O3", "-lineinfo"]
    # Extra nvcc flags for hosts with an unsupported gcc or split Python headers, e.g.
    # ACTIVE_MOE_NVCC_FLAGS="-allow-unsupported-compiler -I/home/me/pyshim"
    flags += os.environ.get("ACTIVE_MOE_NVCC_FLAGS", "").split()
    return load(name="active_moe", sources=[os.path.join(_HERE, "active_moe.cu")],
                extra_cuda_cflags=flags, verbose=False)
