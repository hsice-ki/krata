// Fused active-expert MoE decode step (batch 1) reading GGUF quantized experts directly.
// Same structure as active_moe.cu: one cooperative kernel, one grid barrier.
// Supported row formats (ggml type ids): Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14.
// Slots 0..K-1 are routed experts (ids[s] into the banks); slot K is the shared expert.
// y[j] = sum_s wts[s] * (down_s @ (silu(gate_s @ x) * (up_s @ x)))[j]
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <stdint.h>
namespace cg = cooperative_groups;

#define THREADS 256
#define WARPS (THREADS / 32)
enum { T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };

__host__ __device__ __forceinline__ int block_bytes(int t) {
    return t == T_Q8_0 ? 34 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : 210;
}
__host__ __device__ __forceinline__ int block_elems(int t) { return t == T_Q8_0 ? 32 : 256; }

struct QMat {
    const uint8_t* p;
    long long expert_stride;  // bytes between experts (0 for the shared expert)
    long long row_stride;     // bytes between output rows
    int type;
};

struct Params {
    QMat gate, up, down;      // routed banks
    QMat sgate, sup, sdown;   // shared expert
    const int* ids;           // [K]
    const float* wts;         // [K+1]
    const float* x;           // [H]
    float* act;               // [(K+1)*I] scratch
    float* y;                 // [H]
    int K, H, I;
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// ggml get_scale_min_k4: 6-bit scale and min of sub-block j from the packed 12-byte table.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Dot of the 8 weights at elements [e, e+8) of 256-element chunk `chunk` of a row with xs[0..8).
// e is a multiple of 8, so the 8 weights never straddle a sub-block.
__device__ __forceinline__ float dot8(int t, const uint8_t* row, int chunk, int e, const float* xs) {
    float acc = 0.f;
    if (t == T_Q4_K || t == T_Q5_K) {
        const uint8_t* b = row + (size_t)chunk * block_bytes(t);
        const float d = h2f(b), dmin = h2f(b + 2);
        const int g = e >> 6, hi = (e & 63) >= 32, l = e & 31;
        int s, m;
        scale_min_k4(2 * g + hi, b + 4, s, m);
        const float ds = d * s, dm = dmin * m;
        // blocks and rows are 16-byte multiples, so these 8-byte loads are aligned
        const uint2 q8 = *reinterpret_cast<const uint2*>(b + (t == T_Q4_K ? 16 : 48) + 32 * g + l);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q8);
        if (t == T_Q4_K) {
            #pragma unroll
            for (int k = 0; k < 8; k++) acc += (ds * (hi ? qb[k] >> 4 : qb[k] & 0xF) - dm) * xs[k];
        } else {
            const uint2 h8 = *reinterpret_cast<const uint2*>(b + 16 + l);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&h8);
            const int hbit = 1 << (2 * g + hi);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const int q = (hi ? qb[k] >> 4 : qb[k] & 0xF) + ((hb[k] & hbit) ? 16 : 0);
                acc += (ds * q - dm) * xs[k];
            }
        }
    } else if (t == T_Q6_K) {
        const uint8_t* b = row + (size_t)chunk * 210;  // 210-byte blocks: byte loads only
        const float d = h2f(b + 208);
        const int n = e >> 7, r = e & 127, k4 = r >> 5, l = r & 31;
        const float dsc = d * reinterpret_cast<const int8_t*>(b + 192)[8 * n + (l >> 4) + 2 * k4];
        const uint8_t* ql = b + 64 * n + ((k4 & 1) ? 32 : 0) + l;
        const uint8_t* qh = b + 128 + 32 * n + l;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int lo = (k4 >= 2) ? (ql[k] >> 4) : (ql[k] & 0xF);
            acc += dsc * ((lo | (((qh[k] >> (2 * k4)) & 3) << 4)) - 32) * xs[k];
        }
    } else {  // Q8_0: a 256-element chunk is 8 blocks of 32
        const uint8_t* b = row + (size_t)(chunk * 8 + (e >> 5)) * 34;
        const float d = h2f(b);
        const int8_t* q = reinterpret_cast<const int8_t*>(b + 2 + (e & 31));
        #pragma unroll
        for (int k = 0; k < 8; k++) acc += d * q[k] * xs[k];
    }
    return acc;
}

// Warp-wide dot of a quantized row (length n, multiple of 256) with fp32 xs in shared memory.
__device__ __forceinline__ float dot_row_q(int t, const uint8_t* row, const float* xs, int n, int lane) {
    const int e = lane * 8;
    float acc = 0.f;
    for (int c = 0; c < (n >> 8); c++) acc += dot8(t, row, c, e, xs + c * 256 + e);
    return warp_sum(acc);
}

__device__ __forceinline__ const uint8_t* row_ptr(const QMat& m, int expert, int r) {
    return m.p + expert * m.expert_stride + r * m.row_stride;
}

__global__ void __launch_bounds__(THREADS)
active_moe_q_fused(const Params p) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * WARPS + warp;
    const int nw = gridDim.x * WARPS;
    const int S = p.K + 1;

    for (int k = threadIdx.x; k < p.H; k += THREADS) smem[k] = p.x[k];
    __syncthreads();

    // Phase A: gate/up for every active slot, fused SiLU*mul.
    for (int u = gw; u < S * p.I; u += nw) {
        const int s = u / p.I, i = u - s * p.I;
        const bool routed = s < p.K;
        const int e = routed ? p.ids[s] : 0;
        const QMat& G = routed ? p.gate : p.sgate;
        const QMat& U = routed ? p.up : p.sup;
        const float g = dot_row_q(G.type, row_ptr(G, e, i), smem, p.H, lane);
        const float up = dot_row_q(U.type, row_ptr(U, e, i), smem, p.H, lane);
        if (lane == 0) p.act[u] = (g / (1.f + __expf(-g))) * up;
    }
    grid.sync();

    // Phase C: down projection of all slots, weighted sum, one output row per warp.
    for (int k = threadIdx.x; k < S * p.I; k += THREADS) smem[k] = p.act[k];
    __syncthreads();
    for (int j = gw; j < p.H; j += nw) {
        float acc = 0.f;
        for (int s = 0; s < S; s++) {
            const bool routed = s < p.K;
            const QMat& D = routed ? p.down : p.sdown;
            acc += p.wts[s] * dot_row_q(D.type, row_ptr(D, routed ? p.ids[s] : 0, j),
                                        smem + s * p.I, p.I, lane);
        }
        if (lane == 0) p.y[j] = acc;
    }
}

static QMat make_qmat(const torch::Tensor& t, int type, int rows, int cols, int experts, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kUInt8, name,
                ": must be a contiguous uint8 CUDA tensor of raw GGUF bytes");
    TORCH_CHECK(type == T_Q8_0 || type == T_Q4_K || type == T_Q5_K || type == T_Q6_K, name,
                ": unsupported ggml type ", type);
    TORCH_CHECK(cols % 256 == 0, name, ": row length must be a multiple of 256");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, ": must be 16-byte aligned");
    const long long row = (long long)cols / block_elems(type) * block_bytes(type);
    TORCH_CHECK(t.numel() == row * rows * experts, name, ": byte size does not match its type and shape");
    return QMat{t.data_ptr<uint8_t>(), row * rows, row, type};
}

torch::Tensor active_moe_q_forward(torch::Tensor x,
                                   torch::Tensor gate, int64_t gate_t, torch::Tensor up, int64_t up_t,
                                   torch::Tensor down, int64_t down_t,
                                   torch::Tensor sgate, int64_t sgate_t, torch::Tensor sup, int64_t sup_t,
                                   torch::Tensor sdown, int64_t sdown_t,
                                   torch::Tensor ids, torch::Tensor wts, int64_t E, int64_t I) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32, "x must be fp32 CUDA");
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous(), "ids must be int32 CUDA");
    TORCH_CHECK(wts.is_cuda() && wts.scalar_type() == torch::kFloat32 && wts.is_contiguous(), "wts must be fp32 CUDA");
    const int K = ids.size(0), H = x.size(0);
    TORCH_CHECK(wts.size(0) == K + 1, "wts must have K+1 entries (last is shared)");
    if (K > 0) {
        TORCH_CHECK(ids.min().item<int>() >= 0 && ids.max().item<int>() < E, "expert id out of range");
    }
    Params p{make_qmat(gate, gate_t, I, H, E, "gate"), make_qmat(up, up_t, I, H, E, "up"),
             make_qmat(down, down_t, H, I, E, "down"),
             make_qmat(sgate, sgate_t, I, H, 1, "shared gate"), make_qmat(sup, sup_t, I, H, 1, "shared up"),
             make_qmat(sdown, sdown_t, H, I, 1, "shared down"),
             ids.data_ptr<int>(), wts.data_ptr<float>(), x.data_ptr<float>(), nullptr, nullptr,
             K, H, (int)I};
    p.sgate.expert_stride = p.sup.expert_stride = p.sdown.expert_stride = 0;

    auto act = torch::empty({(K + 1) * I}, x.options());
    auto y = torch::empty({H}, x.options());
    p.act = act.data_ptr<float>();
    p.y = y.data_ptr<float>();

    const size_t smem = (size_t)std::max<int64_t>(H, (K + 1) * I) * sizeof(float);
    C10_CUDA_CHECK(cudaFuncSetAttribute(active_moe_q_fused,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int dev, sms, bpsm = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, active_moe_q_fused, THREADS, smem));
    const int grid = sms * bpsm;  // cooperative launch needs every block co-resident
    TORCH_CHECK(grid > 0, "kernel does not fit on this device");

    void* args[] = {(void*)&p};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)active_moe_q_fused, dim3(grid), dim3(THREADS),
                                               args, smem, at::cuda::getCurrentCUDAStream()));
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("active_moe_q_forward", &active_moe_q_forward,
          "fused active-expert MoE decode step on GGUF quantized experts");
}
