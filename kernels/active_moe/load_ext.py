"""Shared JIT loaders for the fused active-MoE kernels.

load_ext(): active_moe.cu, the per-token kernel (bf16 and GGUF experts, one call per token).
load_prefill_ext(): prefill_mma.cu, the batched prefill path (INT8 tensor cores). It includes moe_common.cuh
and builds as its own module, so its Bank objects are not interchangeable with load_ext()'s.
"""
import os
import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))


def _build(name, source):
    major, minor = torch.cuda.get_device_capability()
    flags = [f"-arch=sm_{major}{minor}", "-O3", "-lineinfo"]
    # Extra nvcc flags for hosts with an unsupported gcc or split Python headers, e.g.
    # ACTIVE_MOE_NVCC_FLAGS="-allow-unsupported-compiler -I/home/me/pyshim"
    flags += os.environ.get("ACTIVE_MOE_NVCC_FLAGS", "").split()
    return load(name=name, sources=[os.path.join(_HERE, source)], extra_cuda_cflags=flags, verbose=False)


def load_ext():
    return _build("active_moe", "active_moe.cu")


def load_prefill_ext():
    return _build("active_moe_prefill", "prefill_mma.cu")


def load_qwen35_ext():
    return _build("qwen35", "qwen35.cu")


def load_qwen35_prefill_ext():
    return _build("qwen35_prefill", "qwen35_prefill.cu")
