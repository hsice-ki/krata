// Fused active-expert MoE decode step (batch 1), one cooperative kernel.
// Slots 0..K-1 are routed experts (ids[s] into the bank); slot K is the shared expert.
// y[j] = sum_s wts[s] * (down_s @ (silu(gate_s @ x) * (up_s @ x)))[j]
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
namespace cg = cooperative_groups;

#define THREADS 256
#define WARPS (THREADS / 32)
typedef __nv_bfloat16 bf16;

struct Params {
    const bf16* gu_bank;  // [E, 2I, H]
    const bf16* dn_bank;  // [E, H, I]
    const bf16* sh_gu;    // [2I, H]
    const bf16* sh_dn;    // [H, I]
    const int* ids;       // [K]
    const float* wts;     // [K+1]
    const bf16* x;        // [H]
    float* act;           // [(K+1)*I] scratch
    float* y;             // [H]
    int K, H, I;
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Warp-wide dot of a bf16 row (length n, even) with an fp32 vector in shared memory.
__device__ __forceinline__ float dot_row(const bf16* row, const float* xs, int n, int lane) {
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(row);
    float acc = 0.f;
    for (int k2 = lane; k2 < (n >> 1); k2 += 32) {
        float2 w = __bfloat1622float2(r2[k2]);
        acc += w.x * xs[2 * k2] + w.y * xs[2 * k2 + 1];
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(THREADS)
active_moe_fused(const Params p) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * WARPS + warp;
    const int nw = gridDim.x * WARPS;
    const int S = p.K + 1;

    for (int k = threadIdx.x; k < p.H; k += THREADS) smem[k] = __bfloat162float(p.x[k]);
    __syncthreads();

    // Phase A: gate/up for every active slot, fused SiLU*mul.
    for (int u = gw; u < S * p.I; u += nw) {
        const int s = u / p.I, i = u - s * p.I;
        const bf16* gu = (s < p.K) ? p.gu_bank + (size_t)p.ids[s] * 2 * p.I * p.H : p.sh_gu;
        float g  = dot_row(gu + (size_t)i * p.H, smem, p.H, lane);
        float up = dot_row(gu + (size_t)(p.I + i) * p.H, smem, p.H, lane);
        if (lane == 0) p.act[u] = (g / (1.f + __expf(-g))) * up;
    }
    grid.sync();

    // Phase C: down projection of all slots, weighted sum, one output row per warp.
    for (int k = threadIdx.x; k < S * p.I; k += THREADS) smem[k] = p.act[k];
    __syncthreads();
    for (int j = gw; j < p.H; j += nw) {
        float acc = 0.f;
        for (int s = 0; s < S; s++) {
            const bf16* dn = (s < p.K) ? p.dn_bank + (size_t)p.ids[s] * p.H * p.I : p.sh_dn;
            acc += p.wts[s] * dot_row(dn + (size_t)j * p.I, smem + s * p.I, p.I, lane);
        }
        if (lane == 0) p.y[j] = acc;
    }
}

torch::Tensor active_moe_forward(torch::Tensor x, torch::Tensor gu_bank, torch::Tensor dn_bank,
                                 torch::Tensor sh_gu, torch::Tensor sh_dn,
                                 torch::Tensor ids, torch::Tensor wts) {
    for (auto* t : {&x, &gu_bank, &dn_bank, &sh_gu, &sh_dn, &ids, &wts}) {
        TORCH_CHECK(t->is_cuda() && t->is_contiguous(), "all inputs must be contiguous CUDA tensors");
    }
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && gu_bank.scalar_type() == torch::kBFloat16 &&
                dn_bank.scalar_type() == torch::kBFloat16 && sh_gu.scalar_type() == torch::kBFloat16 &&
                sh_dn.scalar_type() == torch::kBFloat16, "weights and x must be bfloat16");
    TORCH_CHECK(ids.scalar_type() == torch::kInt32 && wts.scalar_type() == torch::kFloat32,
                "ids must be int32 and wts float32");
    const int K = ids.size(0), H = x.size(0), I = sh_dn.size(1), E = gu_bank.size(0);
    TORCH_CHECK(H % 2 == 0 && I % 2 == 0, "H and I must be even");
    TORCH_CHECK(gu_bank.size(1) == 2 * I && gu_bank.size(2) == H, "gu_bank must be [E, 2I, H]");
    TORCH_CHECK(dn_bank.size(0) == E && dn_bank.size(1) == H && dn_bank.size(2) == I, "dn_bank must be [E, H, I]");
    TORCH_CHECK(sh_gu.size(0) == 2 * I && sh_gu.size(1) == H && sh_dn.size(0) == H && sh_dn.size(1) == I,
                "shared expert shapes must be [2I, H] and [H, I]");
    TORCH_CHECK(wts.size(0) == K + 1, "wts must have K+1 entries (last is shared)");
    if (K > 0) {
        TORCH_CHECK(ids.min().item<int>() >= 0 && ids.max().item<int>() < E, "expert id out of range");
    }
    auto act = torch::empty({(K + 1) * I}, x.options().dtype(torch::kFloat32));
    auto y = torch::empty({H}, x.options().dtype(torch::kFloat32));

    Params p{(const bf16*)gu_bank.data_ptr(), (const bf16*)dn_bank.data_ptr(),
             (const bf16*)sh_gu.data_ptr(), (const bf16*)sh_dn.data_ptr(),
             ids.data_ptr<int>(), wts.data_ptr<float>(), (const bf16*)x.data_ptr(),
             act.data_ptr<float>(), y.data_ptr<float>(), K, H, I};

    const size_t smem = (size_t)std::max(H, (K + 1) * I) * sizeof(float);
    C10_CUDA_CHECK(cudaFuncSetAttribute(active_moe_fused,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int dev, sms, bpsm = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, active_moe_fused, THREADS, smem));
    const int grid = sms * bpsm;  // cooperative launch needs every block co-resident
    TORCH_CHECK(grid > 0, "kernel does not fit on this device");

    void* args[] = {(void*)&p};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)active_moe_fused, dim3(grid),
                                               dim3(THREADS), args, smem,
                                               at::cuda::getCurrentCUDAStream()));
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("active_moe_forward", &active_moe_forward, "fused active-expert MoE decode step");
}
