# Reproducible build and test image for the active-MoE kernels.
# Build from this directory:  docker build -t krata-active-moe .
# Run on GPU 0:               docker run --rm --gpus "device=0" krata-active-moe
# See writeup.md, "Running it".

# CUDA 12.8.1 devel on Ubuntu 24.04: nvcc 12.8, gcc 13 (supported by CUDA 12.8), Python 3.12.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

# Torch 2.11.0 built for CUDA 12.8 (cu128 wheel index).
RUN python3 -m venv /opt/venv \
    && pip install --upgrade pip \
    && pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install gguf==0.19.0 numpy==2.5.5 ninja==1.13.2

WORKDIR /work/active_moe
COPY . /work/active_moe

# The CUDA extensions are built at test time by load_ext.py (torch cpp_extension JIT),
# for the arch of the GPU that is visible at run time.
CMD ["python", "test_active_moe.py"]
