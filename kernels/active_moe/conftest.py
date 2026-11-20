"""Shared pytest fixtures. GPU tests take `ext` or `cuda` and are skipped when no CUDA device is visible."""
import pytest
import torch


@pytest.fixture(scope="session")
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device visible (set CUDA_VISIBLE_DEVICES)")
    return "cuda"


@pytest.fixture(scope="session")
def ext(cuda):
    from load_ext import load_ext  # JIT build, once per session
    return load_ext()
