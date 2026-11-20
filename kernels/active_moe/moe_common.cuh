// Fused active-expert MoE decode step (batch 1), one cooperative kernel for every row format.
// Slots 0..K-1 are routed experts (ids[s] into the banks); slot K is the shared expert.
// y[j] = sum_s wts[s] * (down_s @ (silu(gate_s @ x) * (up_s @ x)))[j]
//
// Row formats: bf16 (ggml type 30) and GGUF blocks (Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14).
// Each format is a struct with `type`, `bytes` and `elems` (one block) and a warp-wide `dot_row`.
// `visit_format` is the only switch over format ids: host sizing and device dispatch both use it.
#pragma once
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <array>
#include <climits>
#include <map>
#include <stdint.h>
#include <utility>
namespace cg = cooperative_groups;

// Set to 1 by the kernel when a routed expert id is outside [0, E). The kernel then uses expert 0
// so it never reads out of bounds. Read and cleared by moe_error(), outside the forward path.
__device__ unsigned int g_moe_err = 0;

#define THREADS 256
#define WARPS (THREADS / 32)

enum : int { T_BF16 = 30, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };  // ggml type ids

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

// Warp-wide dot of a bf16 row (length n, even) with fp32 xs in shared memory.
// Two bf16 values per block, read as bf162 pairs with fp32 accumulation.
struct Bf16Fmt {
    static constexpr int type = T_BF16, bytes = 4, elems = 2;
    __device__ static float dot_row(const uint8_t* row, const float* xs, int n, int lane) {
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(row);
        float acc = 0.f;
        for (int k2 = lane; k2 < (n >> 1); k2 += 32) {
            float2 w = __bfloat1622float2(r2[k2]);
            acc += w.x * xs[2 * k2] + w.y * xs[2 * k2 + 1];
        }
        return warp_sum(acc);
    }
};

// Warp-wide dot of a quantized row (length n, multiple of 256) with fp32 xs in shared memory.
// Lane L takes elements [8L, 8L+8) of every 256-element chunk, through F::dot8.
template <class F>
__device__ float quant_dot_row(const uint8_t* row, const float* xs, int n, int lane) {
    const int e = lane * 8;
    float acc = 0.f;
    for (int c = 0; c < (n >> 8); c++) acc += F::dot8(row, c, e, xs + c * 256 + e);
    return warp_sum(acc);
}

// Q4_K (type 12, 144-byte blocks) and Q5_K (type 13, 176-byte blocks).
// dot8: the 8 weights at elements [e, e+8) of chunk `chunk` of a row, with xs[0..8).
// e is a multiple of 8, so the 8 weights never straddle a sub-block.
template <int Type>
struct KQuant {
    static constexpr int type = Type, bytes = Type == T_Q4_K ? 144 : 176, elems = 256;
    __device__ static float dot8(const uint8_t* row, int chunk, int e, const float* xs) {
        float acc = 0.f;
        const uint8_t* b = row + (size_t)chunk * bytes;
        const float d = h2f(b), dmin = h2f(b + 2);
        const int g = e >> 6, hi = (e & 63) >= 32, l = e & 31;
        int s, m;
        scale_min_k4(2 * g + hi, b + 4, s, m);
        const float ds = d * s, dm = dmin * m;
        // blocks and rows are 16-byte multiples, so these 8-byte loads are aligned
        const uint2 q8 = *reinterpret_cast<const uint2*>(b + (Type == T_Q4_K ? 16 : 48) + 32 * g + l);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q8);
        if (Type == T_Q4_K) {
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
        return acc;
    }
    __device__ static float dot_row(const uint8_t* row, const float* xs, int n, int lane) {
        return quant_dot_row<KQuant>(row, xs, n, lane);
    }
};
using Q4_KFmt = KQuant<T_Q4_K>;
using Q5_KFmt = KQuant<T_Q5_K>;

// Q6_K (type 14, 210-byte blocks). Byte loads only: the blocks are not 16-byte multiples.
struct Q6_KFmt {
    static constexpr int type = T_Q6_K, bytes = 210, elems = 256;
    __device__ static float dot8(const uint8_t* row, int chunk, int e, const float* xs) {
        float acc = 0.f;
        const uint8_t* b = row + (size_t)chunk * bytes;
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
        return acc;
    }
    __device__ static float dot_row(const uint8_t* row, const float* xs, int n, int lane) {
        return quant_dot_row<Q6_KFmt>(row, xs, n, lane);
    }
};

// Q8_0 (type 8, 34-byte blocks of 32 values). A 256-element chunk is 8 blocks.
struct Q8_0Fmt {
    static constexpr int type = T_Q8_0, bytes = 34, elems = 32;
    __device__ static float dot8(const uint8_t* row, int chunk, int e, const float* xs) {
        float acc = 0.f;
        const uint8_t* b = row + (size_t)(chunk * 8 + (e >> 5)) * bytes;
        const float d = h2f(b);
        const int8_t* q = reinterpret_cast<const int8_t*>(b + 2 + (e & 31));
        #pragma unroll
        for (int k = 0; k < 8; k++) acc += d * q[k] * xs[k];
        return acc;
    }
    __device__ static float dot_row(const uint8_t* row, const float* xs, int n, int lane) {
        return quant_dot_row<Q8_0Fmt>(row, xs, n, lane);
    }
};

// Any other type id. Rejected by the host checks; never reached on the device.
struct NoFmt {
    static constexpr int type = -1, bytes = 0, elems = 1;
    __device__ static float dot_row(const uint8_t*, const float*, int, int) { return 0.f; }
};

// The one table of row formats. Adding a format means one struct and one case here.
template <class Op>
__host__ __device__ auto visit_format(int t, Op op) -> decltype(op(Bf16Fmt{})) {
    switch (t) {
        case T_BF16: return op(Bf16Fmt{});
        case T_Q8_0: return op(Q8_0Fmt{});
        case T_Q4_K: return op(Q4_KFmt{});
        case T_Q5_K: return op(Q5_KFmt{});
        case T_Q6_K: return op(Q6_KFmt{});
        default:     return op(NoFmt{});
    }
}

struct FormatInfo { bool known; int bytes, elems; };
struct InfoOp {
    template <class F> __host__ __device__ FormatInfo operator()(F) const {
        return FormatInfo{F::type >= 0, F::bytes, F::elems};
    }
};
struct RowDot {
    const uint8_t* row; const float* xs; int n, lane;
    template <class F> __device__ float operator()(F) const { return F::dot_row(row, xs, n, lane); }
};

// One matrix as the kernel sees it: row r of expert e starts at p + e * expert_stride + r * row_stride.
struct Mat {
    const uint8_t* p;
    long long expert_stride, row_stride;
    int type;
};

__device__ __forceinline__ float row_dot(const Mat& m, int expert, int r, const float* xs, int n, int lane) {
    return visit_format(m.type, RowDot{m.p + expert * m.expert_stride + r * m.row_stride, xs, n, lane});
}

struct Params {
    Mat gate, up, down;      // routed bank, expert chosen by ids[s]
    Mat sgate, sup, sdown;   // shared expert (expert 0)
    const int* ids;          // [K]
    const float* wts;        // [K+1]
    const float* x;          // [H]
    float* act;              // [(K+1)*I] scratch
    float* y;                // [H]
    int K, H, I, E;
};

__global__ void __launch_bounds__(THREADS)
moe_fused(const Params p) {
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
        int e = routed ? p.ids[s] : 0;
        if ((unsigned)e >= (unsigned)p.E) {
            if (lane == 0) atomicOr(&g_moe_err, 1u);
            e = 0;
        }
        const Mat& G = routed ? p.gate : p.sgate;
        const Mat& U = routed ? p.up : p.sup;
        const float g  = row_dot(G, e, i, smem, p.H, lane);
        const float up = row_dot(U, e, i, smem, p.H, lane);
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
            const Mat& D = routed ? p.down : p.sdown;
            const int e = routed ? min(max(p.ids[s], 0), p.E - 1) : 0;  // range was checked in phase A
            acc += p.wts[s] * row_dot(D, e, j, smem + s * p.I, p.I, lane);
        }
        if (lane == 0) p.y[j] = acc;
    }
}

inline int checked_int(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= INT_MAX, what, " = ", v, " does not fit in int32");
    return (int)v;
}

// A weight tensor as raw bytes plus its format and per-expert shape. A Bank is either a whole
// [E, rows, cols] tensor or a block of rows of one (split_rows), so bf16 gate and up can be views of
// one gate_up tensor. Built from a CUDA tensor; every check runs here, before any launch.
struct Bank {
    torch::Tensor bytes;      // flat uint8 CUDA storage, shared by the views of one tensor
    int type;
    int64_t rows, cols;       // per expert
    int64_t experts;
    int64_t expert_stride;    // bytes between experts of the whole tensor
    int64_t row_stride;       // bytes per row
    int64_t offset;           // bytes from the storage start to row 0 of expert 0

    Bank(torch::Tensor t, int type_, int64_t rows_, int64_t cols_)
        : type(type_), rows(rows_), cols(cols_), offset(0) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "Bank: weights must be a contiguous CUDA tensor");
        const FormatInfo fi = visit_format(type, InfoOp{});
        TORCH_CHECK(fi.known, "Bank: unsupported ggml type ", type,
                    " (supported: BF16=30, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14)");
        TORCH_CHECK(rows > 0 && cols > 0, "Bank: rows and cols must be positive, got ", rows, " x ", cols);
        TORCH_CHECK(cols % fi.elems == 0, "Bank: cols = ", cols, " must be a multiple of ", fi.elems,
                    " for type ", type);
        bytes = t.reshape({-1}).view(torch::kUInt8);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(bytes.data_ptr()) % 16 == 0, "Bank: weights must be 16-byte aligned");
        row_stride = cols / fi.elems * fi.bytes;
        expert_stride = rows * row_stride;
        const int64_t total = bytes.numel();
        TORCH_CHECK(total > 0 && total % expert_stride == 0, "Bank: ", total, " bytes do not hold whole [",
                    rows, " x ", cols, "] experts of type ", type);
        experts = total / expert_stride;
        checked_int(rows, "Bank rows");
        checked_int(cols, "Bank cols");
        checked_int(experts, "Bank experts");
    }

    // The first n rows and the remaining rows, both views of the same storage.
    std::pair<Bank, Bank> split_rows(int64_t n) const {
        TORCH_CHECK(n > 0 && n < rows, "Bank.split_rows: need 0 < n < rows = ", rows, ", got ", n);
        Bank first = *this, rest = *this;
        first.rows = n;
        rest.rows = rows - n;
        rest.offset = offset + n * row_stride;
        return {first, rest};
    }
};

inline Mat as_mat(const Bank& b) {
    return Mat{b.bytes.data_ptr<uint8_t>() + b.offset, b.expert_stride, b.row_stride, b.type};
}

// Launcher: checks, scratch allocation, shared memory, occupancy and the cooperative launch.
// Grid size of the cooperative launch for (device, smem): every block co-resident, so
// blocks = SMs * blocks per SM. Occupancy and the attribute are queried once per key.
inline int cooperative_grid(int dev, size_t smem, int64_t smem64, int64_t K, int64_t I) {
    static std::map<std::pair<int, size_t>, int> cache;
    const auto key = std::make_pair(dev, smem);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int max_optin = 0, sms = 0, bpsm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    TORCH_CHECK(smem64 <= max_optin, "active_moe: K=", K, " and I=", I, " need ", smem64,
                " bytes of dynamic shared memory (max(H, (K+1)*I) fp32 values), but this device allows ",
                max_optin, " per block; reduce K or I");
    C10_CUDA_CHECK(cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, moe_fused, THREADS, smem));
    const int grid = sms * bpsm;
    TORCH_CHECK(grid > 0, "kernel does not fit on this device");
    cache[key] = grid;
    return grid;
}

// Device-side id check result since the last clear: true if a routed id was out of range.
// Synchronizes with the device; call it from tests, not from the forward path.
inline bool moe_error(bool clear) {
    unsigned int v = 0;
    C10_CUDA_CHECK(cudaMemcpyFromSymbol(&v, g_moe_err, sizeof v));
    if (clear && v) {
        const unsigned int zero = 0;
        C10_CUDA_CHECK(cudaMemcpyToSymbol(g_moe_err, &zero, sizeof zero));
    }
    return v != 0;
}

inline torch::Tensor moe_forward(torch::Tensor x, std::array<Bank, 3> routed, std::array<Bank, 3> shared,
                                 torch::Tensor ids, torch::Tensor wts) {
    const Bank &gate = routed[0], &up = routed[1], &down = routed[2];
    const Bank &sgate = shared[0], &sup = shared[1], &sdown = shared[2];
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.dim() == 1,
                "x must be a 1-D contiguous fp32 CUDA tensor");
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32 && ids.dim() == 1,
                "ids must be a 1-D contiguous int32 CUDA tensor with one expert index per routed slot, got ",
                ids.dim(), " dimensions");
    const int64_t K = ids.size(0);
    TORCH_CHECK(K >= 1, "ids must name at least one routed expert (K >= 1), got K = ", K);
    TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.scalar_type() == torch::kFloat32 && wts.dim() == 1 &&
                wts.size(0) == K + 1, "wts must be a 1-D contiguous fp32 CUDA tensor with K+1 = ", K + 1,
                " entries (the last one is the shared expert)");

    const int64_t H = gate.cols, I = gate.rows, E = gate.experts;
    TORCH_CHECK(x.size(0) == H, "x must have H = ", H, " entries (gate.cols), got ", x.size(0));
    TORCH_CHECK(up.rows == I && up.cols == H && up.experts == E,
                "up must match gate: [E, I, H] = [", E, ", ", I, ", ", H, "]");
    TORCH_CHECK(down.rows == H && down.cols == I && down.experts == E,
                "down must be [E, H, I] = [", E, ", ", H, ", ", I, "]");
    TORCH_CHECK(sgate.experts == 1 && sgate.rows == I && sgate.cols == H,
                "shared gate must be [I, H] = [", I, ", ", H, "]");
    TORCH_CHECK(sup.experts == 1 && sup.rows == I && sup.cols == H,
                "shared up must be [I, H] = [", I, ", ", H, "]");
    TORCH_CHECK(sdown.experts == 1 && sdown.rows == H && sdown.cols == I,
                "shared down must be [H, I] = [", H, ", ", I, "]");
    for (const Bank* b : {&gate, &up, &down, &sgate, &sup, &sdown}) {
        TORCH_CHECK(b->bytes.get_device() == x.get_device(), "all weights must be on the device of x");
    }
    checked_int(H, "H");
    checked_int(I, "I");
    const int Ei = checked_int(E, "E");
    // ids are range-checked on the device (g_moe_err), so the forward path never waits for the GPU.

    const int64_t smem64 = std::max(H, (K + 1) * I) * (int64_t)sizeof(float);
    int dev;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    const size_t smem = (size_t)smem64;
    const int grid = cooperative_grid(dev, smem, smem64, K, I);

    auto act = torch::empty({(K + 1) * I}, x.options());
    auto y = torch::empty({H}, x.options());
    Params p;
    p.gate = as_mat(gate); p.up = as_mat(up); p.down = as_mat(down);
    p.sgate = as_mat(sgate); p.sup = as_mat(sup); p.sdown = as_mat(sdown);
    p.sgate.expert_stride = p.sup.expert_stride = p.sdown.expert_stride = 0;
    p.ids = ids.data_ptr<int>();
    p.wts = wts.data_ptr<float>();
    p.x = x.data_ptr<float>();
    p.act = act.data_ptr<float>();
    p.y = y.data_ptr<float>();
    p.K = (int)K; p.H = (int)H; p.I = (int)I; p.E = Ei;

    void* args[] = {(void*)&p};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)moe_fused, dim3(grid), dim3(THREADS), args, smem,
                                               at::cuda::getCurrentCUDAStream()));
    return y;
}
