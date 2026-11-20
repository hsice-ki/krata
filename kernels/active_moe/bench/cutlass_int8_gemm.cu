// CUTLASS INT8 GEMM ceiling for the batched prefill shapes (issue #46). Built against a CUTLASS checkout, e.g.:
//   git clone --depth 1 https://github.com/NVIDIA/cutlass.git cutlass
//   nvcc -O3 -std=c++17 -arch=sm_86 -allow-unsupported-compiler -w -I cutlass/include -I cutlass/tools/util/include -o cutlass_int8_gemm cutlass_int8_gemm.cu
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./cutlass_int8_gemm
// CUTLASS INT8 tensor-core GEMM ceiling at MoE shapes on sm_86. C[M,N] (int32) = A[M,K] (int8, row) * B[K,N] (int8, col).
// Batched: `batch` independent GEMMs (one per active expert). Timing: CUDA events, median of 7 timed loops.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "cutlass/gemm/device/gemm_batched.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/epilogue/thread/linear_combination.h"

using Epi = cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>;
using Gemm = cutlass::gemm::device::GemmBatched<
    int8_t, cutlass::layout::RowMajor,
    int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    Epi,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3>;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

static double run(int M, int N, int K, int batch) {
    int8_t *A, *B; int32_t *C;
    size_t sA = (size_t)M * K, sB = (size_t)N * K, sC = (size_t)M * N;
    CK(cudaMalloc(&A, sA * batch)); CK(cudaMalloc(&B, sB * batch)); CK(cudaMalloc(&C, sC * batch * 4));
    CK(cudaMemset(A, 1, sA * batch)); CK(cudaMemset(B, 1, sB * batch));
    Gemm::Arguments args({M, N, K},
                         {A, K}, (int64_t)sA,
                         {B, K}, (int64_t)sB,
                         {C, N}, (int64_t)sC,
                         {C, N}, (int64_t)sC,
                         {1, 0}, batch);
    Gemm gemm;
    size_t ws = Gemm::get_workspace_size(args);
    void* wsp = nullptr;
    if (ws) CK(cudaMalloc(&wsp, ws));
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) { printf("cannot implement M=%d N=%d K=%d\n", M, N, K); exit(1); }

    gemm.initialize(args, wsp);
    for (int i = 0; i < 5; i++) gemm(); // warm-up
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    const int loops = 20;
    for (int r = 0; r < 7; r++) {
        cudaEventRecord(s);
        for (int i = 0; i < loops; i++) gemm();
        cudaEventRecord(e); cudaEventSynchronize(e);
        float t; cudaEventElapsedTime(&t, s, e);
        ms.push_back(t / loops);
    }
    CK(cudaDeviceSynchronize());
    std::sort(ms.begin(), ms.end());
    double med = ms[3];
    double tops = 2.0 * M * N * K * batch / (med * 1e-3) / 1e12;
    printf("{\"M\": %d, \"N\": %d, \"K\": %d, \"batch\": %d, \"ms_median\": %.4f, \"ms_min\": %.4f, \"ms_max\": %.4f, \"tops\": %.2f}\n",
           M, N, K, batch, med, ms[0], ms[6], tops);
    cudaFree(A); cudaFree(B); cudaFree(C); if (wsp) cudaFree(wsp);
    return tops;
}

int main() {
    // Ceiling check on a large square GEMM first (the library should be far above the 20 TOPS of torch's INT8).
    run(8192, 8192, 8192, 1);
    // MoE shapes: tokens per expert M in {75, 150}; gate/up N=512 K=2048; down N=2048 K=512.
    // batch=1: one expert alone. batch=256: all experts of one layer, one launch per layer.
    const int Ms[] = {75, 150};
    for (int M : Ms) for (int batch : {1, 256}) {
        run(M, 512, 2048, batch);
        run(M, 2048, 512, batch);
    }
    return 0;
}
