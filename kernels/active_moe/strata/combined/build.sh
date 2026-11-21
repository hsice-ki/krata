#!/bin/sh
# usage: build.sh STRATA_TREE   (a tree with the series applied; GPU host toolchain). Binary: STRATA_TREE/build/strata
set -e
. ~/megakernels/prototype/env.sh
CM=${CM:-$HOME/krata-work/measure-real-states-3060/buildtools/bin/cmake}
cd "$1"
nice -n 19 "$CM" -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DCMAKE_CUDA_HOST_COMPILER=g++ -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
nice -n 19 "$CM" --build build --target strata -j12
