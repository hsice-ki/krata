// Fused active-expert MoE decode step (batch 1), one cooperative kernel for every row format.
// Slots 0..K-1 are routed experts (ids[s] into the banks); slot K is the shared expert, if one is given.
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
#include <tuple>
#include <utility>
namespace cg = cooperative_groups;

// Set to 1 by the kernel when a routed expert id is outside [0, E). The kernel then uses expert 0
// so it never reads out of bounds. Read and cleared by moe_error(), outside the forward path.
__device__ unsigned int g_moe_err = 0;

#define THREADS 256
#define WARPS (THREADS / 32)
#define MAX_SLOTS 12  // phase C runs 3 steps of 4 slots

enum : int { T_BF16 = 30, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };  // ggml type ids


__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// ggml get_scale_min_k4: 6-bit scale and min of sub-block j from the packed 12-byte table.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Activations of one matrix product. Bf16 rows read xs (fp32). Quantized rows read two int8 terms per
// value, x ~= xq * xd[b] + xr * xd2[b] for block b of 32 values: xq is the value rounded to int8 with
// scale amax / 127, xr the rounding residual with its own scale. One term alone gives about 1e-2 relative
// error on real activations; the second term brings it to about 1e-4 and still uses __dp4a.
struct Vec {
    const float* xs;
    const int8_t* xq;
    const int8_t* xr;
    const float* xd;
    const float* xd2;
};

// Sum over the lanes of a group of G consecutive lanes (G a power of 2, at most 32); every lane gets the sum.
__device__ __forceinline__ float group_sum(float v, int G) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) if (o < G) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Max or sum over the whole block; every thread gets the result. red holds WARPS floats.
__device__ float block_reduce(float v, bool is_max, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, ov) : v + ov;
    }
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < WARPS; w++) r = is_max ? fmaxf(r, red[w]) : r + red[w];
    __syncthreads();
    return r;
}

// Keeps the larger value; on equal values the lower index (the tie rule of the router).
__device__ __forceinline__ void pair_best(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}

// Quantize n fp32 values (n a multiple of 32, in global or shared memory) into the two int8 terms, per block
// of 32. Every thread of the block calls it; the caller syncs before reading xq, xr, xd or xd2.
__device__ void quantize_values(const float* xs, int8_t* xq, int8_t* xr, float* xd, float* xd2, int n) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll 3
    for (int b = warp; b < (n >> 5); b += WARPS) {
        const float v = xs[32 * b + lane];
        const float amax = warp_max(fabsf(v));
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        const int q1 = __float2int_rn(v * inv);
        const float r = v - q1 * (amax * (1.f / 127.f));
        const float amax2 = warp_max(fabsf(r));
        const float inv2 = amax2 > 0.f ? 127.f / amax2 : 0.f;
        xq[32 * b + lane] = (int8_t)q1;
        xr[32 * b + lane] = (int8_t)__float2int_rn(r * inv2);
        if (lane == 0) {
            xd[b] = amax * (1.f / 127.f);
            xd2[b] = amax2 * (1.f / 127.f);
        }
    }
}

// 16 bytes at a 16-byte aligned address, and at a 2-byte aligned address (two halfword loads each).
__device__ __forceinline__ uint4 ld16a(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint4 ld16u(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return make_uint4((unsigned)h[0] | ((unsigned)h[1] << 16), (unsigned)h[2] | ((unsigned)h[3] << 16),
                      (unsigned)h[4] | ((unsigned)h[5] << 16), (unsigned)h[6] | ((unsigned)h[7] << 16));
}

// Int8 dot product of 16 packed values with 16 packed values.
__device__ __forceinline__ int dp16(uint4 w, uint4 x) {
    return __dp4a((int)w.x, (int)x.x, __dp4a((int)w.y, (int)x.y, __dp4a((int)w.z, (int)x.z, __dp4a((int)w.w, (int)x.w, 0))));
}

// Warp-wide dot of a bf16 row (length n, even) with fp32 xs in shared memory.
// Two bf16 values per block, read as bf162 pairs with fp32 accumulation.
struct Bf16Fmt {
    static constexpr int type = T_BF16, bytes = 4, elems = 2;
    __device__ static float dot_row(const uint8_t* row, const Vec& v, int n, int lane, int G) {
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(row);
        float acc = 0.f;
        for (int k2 = lane; k2 < (n >> 1); k2 += G) {
            float2 w = __bfloat1622float2(r2[k2]);
            acc += w.x * v.xs[2 * k2] + w.y * v.xs[2 * k2 + 1];
        }
        return group_sum(acc, G);
    }
};

// Dot of a quantized row (length n, multiple of 256 for K-quants) with the int8 activations, over a group of
// G lanes (lane = index within the group). A unit is 32 weights; lane L takes units L, L+G, ...
// F::unit returns the partial dot product of one unit.
template <class F>
__device__ float quant_dot_row(const uint8_t* row, const Vec& v, int n, int lane, int G) {
    float acc = 0.f;
    #pragma unroll 2
    for (int u = lane; u < (n >> 5); u += G) acc += F::unit(row, u, v);
    return group_sum(acc, G);
}

// One 16-value group of a unit: the weights are packed nibbles or bits in w (4 words), the activations
// are the 16 values at element e (int8 terms xq and xr). Returns sum over the group of q * x and of x,
// with x = xq * xd + xr * xd2 for the 32-block that holds e.
struct Group {
    float dot, sum;  // sum of q * x and of x
};
__device__ __forceinline__ Group group_dot(const uint32_t* w, const Vec& v, int e) {
    const int* x1 = reinterpret_cast<const int*>(v.xq + e);
    const int* x2 = reinterpret_cast<const int*>(v.xr + e);
    int d1 = 0, d2 = 0, s1 = 0, s2 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        d1 = __dp4a((int)w[k], x1[k], d1);
        d2 = __dp4a((int)w[k], x2[k], d2);
        s1 = __dp4a(x1[k], 0x01010101, s1);
        s2 = __dp4a(x2[k], 0x01010101, s2);
    }
    const float a = v.xd[e >> 5], b = v.xd2[e >> 5];
    return Group{a * d1 + b * d2, a * s1 + b * s2};
}

// Q4_K (type 12, 144-byte blocks) and Q5_K (type 13, 176-byte blocks).
// Unit u of a row: chunk c = u >> 3 (256 values) and t = u & 7. g = t >> 1: sub-blocks 2g and 2g+1 share the
// 32 packed bytes qs[32g..32g+32). h = t & 1: bytes 16h..16h+16. The 16 bytes give 16 low-nibble weights of
// sub-block 2g and 16 high-nibble weights of sub-block 2g+1.
template <int Type>
struct KQuant {
    static constexpr int type = Type, bytes = Type == T_Q4_K ? 144 : 176, elems = 256;
    __device__ static float unit(const uint8_t* row, int u, const Vec& v) {
        const int c = u >> 3, t = u & 7, g = t >> 1, h = t & 1;
        const uint8_t* b = row + (size_t)c * bytes;
        const float d = h2f(b), dmin = h2f(b + 2);
        int slo, mlo, shi, mhi;
        scale_min_k4(2 * g, b + 4, slo, mlo);
        scale_min_k4(2 * g + 1, b + 4, shi, mhi);
        const uint4 qs = ld16a(b + (Type == T_Q4_K ? 16 : 48) + 32 * g + 16 * h);
        const uint4 qh = Type == T_Q5_K ? ld16a(b + 16 + 16 * h) : make_uint4(0, 0, 0, 0);
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(&qs);
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(&qh);
        uint32_t lo[4], hi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            lo[k] = qw[k] & 0x0F0F0F0Fu;
            hi[k] = (qw[k] >> 4) & 0x0F0F0F0Fu;
            if (Type == T_Q5_K) {
                lo[k] |= ((hw[k] >> (2 * g)) & 0x01010101u) << 4;
                hi[k] |= ((hw[k] >> (2 * g + 1)) & 0x01010101u) << 4;
            }
        }
        const int E = c * 256 + 64 * g + 16 * h;  // first element of the low group; the high group is E + 32
        const Group gl = group_dot(lo, v, E), gh = group_dot(hi, v, E + 32);
        // weight = (d * sc) * q - (dmin * m) for each sub-block
        return (d * slo) * gl.dot - (dmin * mlo) * gl.sum + (d * shi) * gh.dot - (dmin * mhi) * gh.sum;
    }
    __device__ static float dot_row(const uint8_t* row, const Vec& v, int n, int lane, int G) {
        return quant_dot_row<KQuant>(row, v, n, lane, G);
    }
};
using Q4_KFmt = KQuant<T_Q4_K>;
using Q5_KFmt = KQuant<T_Q5_K>;

// Q6_K (type 14, 210-byte blocks, so only 2-byte aligned loads). Unit u: chunk c = u >> 3, t = u & 7:
// half n = t >> 2 (128 values), j = (t >> 1) & 1, h = t & 1. ql[64n+32j+16h..) gives the low nibbles of
// values 128n+32j+16h+i (scale 8n+2j+h, high bits at shift 2j) and the high nibbles of the values 64 later
// (scale 8n+2j+4+h, high bits at shift 2j+4). Values are 6-bit, so the weight is d*sc*(q - 32).
struct Q6_KFmt {
    static constexpr int type = T_Q6_K, bytes = 210, elems = 256;
    __device__ static float unit(const uint8_t* row, int u, const Vec& v) {
        const int c = u >> 3, t = u & 7, n = t >> 2, j = (t >> 1) & 1, h = t & 1;
        const uint8_t* b = row + (size_t)c * bytes;
        const float d = h2f(b + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const uint4 ql = ld16u(b + 64 * n + 32 * j + 16 * h);
        const uint4 qh = ld16u(b + 128 + 32 * n + 16 * h);
        const uint32_t* qlw = reinterpret_cast<const uint32_t*>(&ql);
        const uint32_t* qhw = reinterpret_cast<const uint32_t*>(&qh);
        uint32_t lo[4], hi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            lo[k] = (qlw[k] & 0x0F0F0F0Fu) | (((qhw[k] >> (2 * j)) & 0x03030303u) << 4);
            hi[k] = ((qlw[k] >> 4) & 0x0F0F0F0Fu) | (((qhw[k] >> (2 * j + 4)) & 0x03030303u) << 4);
        }
        const int E = c * 256 + 128 * n + 32 * j + 16 * h;
        const Group gl = group_dot(lo, v, E), gh = group_dot(hi, v, E + 64);
        return d * sc[8 * n + 2 * j + h] * (gl.dot - 32.f * gl.sum) + d * sc[8 * n + 2 * j + 4 + h] * (gh.dot - 32.f * gh.sum);
    }
    __device__ static float dot_row(const uint8_t* row, const Vec& v, int n, int lane, int G) {
        return quant_dot_row<Q6_KFmt>(row, v, n, lane, G);
    }
};

// Q8_0 (type 8, 34-byte blocks of 32 values): unit u is block u, which is also activation block u.
struct Q8_0Fmt {
    static constexpr int type = T_Q8_0, bytes = 34, elems = 32;
    __device__ static float unit(const uint8_t* row, int u, const Vec& v) {
        const uint8_t* b = row + (size_t)u * bytes;
        const uint4 q0 = ld16u(b + 2), q1 = ld16u(b + 18);
        const uint4 x0 = *reinterpret_cast<const uint4*>(v.xq + 32 * u);
        const uint4 x1 = *reinterpret_cast<const uint4*>(v.xq + 32 * u + 16);
        const uint4 r0 = *reinterpret_cast<const uint4*>(v.xr + 32 * u);
        const uint4 r1 = *reinterpret_cast<const uint4*>(v.xr + 32 * u + 16);
        const float a = v.xd[u], bb = v.xd2[u];
        return h2f(b) * (a * (float)(dp16(q0, x0) + dp16(q1, x1)) + bb * (float)(dp16(q0, r0) + dp16(q1, r1)));
    }
    __device__ static float dot_row(const uint8_t* row, const Vec& v, int n, int lane, int G) {
        return quant_dot_row<Q8_0Fmt>(row, v, n, lane, G);
    }
};

#include "iq_formats.cuh"

// Any other type id. Rejected by the host checks; never reached on the device.
struct NoFmt {
    static constexpr int type = -1, bytes = 0, elems = 1;
    __device__ static float dot_row(const uint8_t*, const Vec&, int, int, int) { return 0.f; }
};

// The one table of row formats. Adding a format means one struct and one case here. IQ = false is the Q
// set (bf16 and the four Q types, the code the kernel had before the IQ formats); IQ = true adds the IQ types.
template <bool IQ, class Op>
__host__ __device__ auto visit_format(int t, Op op) -> decltype(op(Bf16Fmt{})) {
    switch (t) {
        case T_BF16: return op(Bf16Fmt{});
        case T_Q8_0: return op(Q8_0Fmt{});
        case T_Q4_K: return op(Q4_KFmt{});
        case T_Q5_K: return op(Q5_KFmt{});
        case T_Q6_K: return op(Q6_KFmt{});
        default: break;
    }
    if constexpr (IQ) {
        switch (t) {
            case T_IQ2_XS:  return op(IQ2_XSFmt{});
            case T_IQ3_XXS: return op(IQ3_XXSFmt{});
            case T_IQ3_S:   return op(IQ3_SFmt{});
            default: break;
        }
    }
    return op(NoFmt{});
}

struct FormatInfo { bool known; int bytes, elems; };
struct InfoOp {
    template <class F> __host__ __device__ FormatInfo operator()(F) const {
        return FormatInfo{F::type >= 0, F::bytes, F::elems};
    }
};
struct RowDot {
    const uint8_t* row; Vec v; int n, lane, G;
    template <class F> __device__ float operator()(F) const { return F::dot_row(row, v, n, lane, G); }
};

// One matrix as the kernel sees it: row r of expert e starts at p + e * expert_stride + r * row_stride.
struct Mat {
    const uint8_t* p;
    long long expert_stride, row_stride;
    int type;
};

// Dot of row r of expert `expert`, over a group of G lanes (lane = index within the group).
template <bool IQ>
__device__ __forceinline__ float row_dot(const Mat& m, int expert, int r, const Vec& v, int n, int lane, int G) {
    return visit_format<IQ>(m.type,RowDot{m.p + expert * m.expert_stride + r * m.row_stride, v, n, lane, G});
}

struct Params {
    Mat gate, up, down;      // routed bank, expert chosen by the slot's id
    Mat sgate, sup, sdown;   // shared expert (expert 0)
    const int* ids;          // [K] ids path: routed expert ids
    const float* wts;        // [K+1] ids path: weights, the shared expert's last
    const float* x;          // [H]
    float* act;              // [(K+1)*I] scratch
    float* y;                // [H]
    int K, H, I, E;
    int S;                   // slots: K routed, plus 1 if there is a shared expert
    int nf;                  // activation slots: max(H, (K+1)*I)
    int f32;                 // 1 if a bf16 bank needs the fp32 activations in shared memory
    int route;               // 1: phase 0 computes ids and weights from the router (ids and wts unused)
    int route_bytes;         // shared memory bytes of the route arrays, a multiple of 16
    const float* router;     // route path: [E, H] fp32 router weights
    const float* shgate;     // route path: [H] fp32 shared-expert gate
    float* lg;               // route path: [E+1] logits scratch (E router rows, then the shared gate)
    int* out_ids;            // route path: [K] routes, written by block 0 for the caller
    float* out_wts;          // route path: [K+1] weights, written by block 0 for the caller
};

// Routes from the logits in p.lg, run by every block (so no barrier is needed after it): softmax over the E
// experts, top-K by probability with ties to the lower index, renormalized, and the shared-expert sigmoid last.
// Writes sids[K] and swts[K+1] in shared memory. sprob holds E probabilities.
__device__ void route_block(const Params& p, float* sprob, float* swts, int* sids, float* red, int* redi) {
    const int tid = threadIdx.x;
    float m = -INFINITY;
    for (int e = tid; e < p.E; e += THREADS) m = fmaxf(m, p.lg[e]);
    m = block_reduce(m, true, red);
    float s = 0.f;
    for (int e = tid; e < p.E; e += THREADS) { sprob[e] = expf(p.lg[e] - m); s += sprob[e]; }
    const float inv = 1.f / block_reduce(s, false, red);
    for (int e = tid; e < p.E; e += THREADS) sprob[e] *= inv;
    __syncthreads();
    for (int r = 0; r < p.K; r++) {
        // taken experts hold -1, below every probability (all probabilities are >= 0)
        float bv = -2.f;
        int bi = p.E;
        for (int e = tid; e < p.E; e += THREADS) pair_best(bv, bi, sprob[e], e);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) pair_best(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
        if ((tid & 31) == 0) { red[tid >> 5] = bv; redi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = red[0];
            int i = redi[0];
            for (int w = 1; w < WARPS; w++) pair_best(v, i, red[w], redi[w]);
            swts[r] = v;
            sids[r] = i;
            sprob[i] = -1.f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.f;
        for (int r = 0; r < p.K; r++) sum += swts[r];
        for (int r = 0; r < p.K; r++) swts[r] /= sum;
        swts[p.K] = 1.f / (1.f + expf(-p.lg[p.E]));
    }
    __syncthreads();
}

template <bool IQ>
__global__ void __launch_bounds__(THREADS)
moe_fused(const Params p) {
    cg::grid_group grid = cg::this_grid();
    // Shared memory, in this order: the route arrays (p.route_bytes: E probabilities, K+1 weights, K ids, and
    // WARPS floats and ints for the block reductions), then p.nf fp32 activations (bf16 rows only), then two p.nf
    // int8 terms, then two fp32 scales per 32 values. Quantized rows read their activations from global memory.
    extern __shared__ __align__(16) float smem[];
    float* sprob = smem;
    float* swts = sprob + p.E;
    int* sids = reinterpret_cast<int*>(swts + p.K + 1);
    float* red = reinterpret_cast<float*>(sids + p.K);
    int* redi = reinterpret_cast<int*>(red + WARPS);
    char* after = reinterpret_cast<char*>(smem) + p.route_bytes;
    float* xs = p.f32 ? reinterpret_cast<float*>(after) : nullptr;
    int8_t* xq = reinterpret_cast<int8_t*>(after + (p.f32 ? 4 * p.nf : 0));
    int8_t* xr = xq + p.nf;
    float* xd = reinterpret_cast<float*>(xr + p.nf);
    float* xd2 = xd + (p.nf >> 5);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * WARPS + warp;
    const int nw = gridDim.x * WARPS;
    const int S = p.S;

    if (p.f32) for (int k = threadIdx.x; k < p.H; k += THREADS) xs[k] = p.x[k];
    quantize_values(p.x, xq, xr, xd, xd2, p.H);
    __syncthreads();
    const Vec xv{xs, xq, xr, xd, xd2};

    // Phase 0 (route path): router logits, one warp per row (E experts, then the shared gate), then a grid
    // barrier, then the routes in every block. The ids path copies its ids and weights into shared memory.
    if (p.route) {
        for (int r = gw; r <= p.E; r += nw) {
            const float* w = r < p.E ? p.router + (long long)r * p.H : p.shgate;
            float acc = 0.f;
            for (int k = lane; k < p.H; k += 32) acc += w[k] * p.x[k];
            acc = group_sum(acc, 32);
            if (lane == 0) p.lg[r] = acc;
        }
        grid.sync();
        route_block(p, sprob, swts, sids, red, redi);
        if (blockIdx.x == 0)
            for (int t = threadIdx.x; t <= p.K; t += THREADS) {
                if (t < p.K) p.out_ids[t] = sids[t];
                p.out_wts[t] = swts[t];
            }
    } else {
        for (int k = threadIdx.x; k < S; k += THREADS) {
            swts[k] = p.wts[k];
            if (k < p.K) sids[k] = p.ids[k];
        }
        __syncthreads();
    }

    // Phase A: gate/up for every active slot, fused SiLU*mul.
    for (int u = gw; u < S * p.I; u += nw) {
        const int s = u / p.I, i = u - s * p.I;
        const bool routed = s < p.K;
        int e = routed ? sids[s] : 0;
        if ((unsigned)e >= (unsigned)p.E) {
            if (lane == 0) atomicOr(&g_moe_err, 1u);
            e = 0;
        }
        const Mat& G = routed ? p.gate : p.sgate;
        const Mat& U = routed ? p.up : p.sup;
        const float g  = row_dot<IQ>(G, e, i, xv, p.H, lane, 32);
        const float up = row_dot<IQ>(U, e, i, xv, p.H, lane, 32);
        if (lane == 0) p.act[u] = (g / (1.f + __expf(-g))) * up;
    }
    grid.sync();

    // Phase C: down projection of all slots, weighted sum, one output row per warp. The warp runs the
    // slots in steps of four: each 8-lane group takes one slot, and the four group sums are added at the end.
    if (p.f32) for (int k = threadIdx.x; k < S * p.I; k += THREADS) xs[k] = p.act[k];
    quantize_values(p.act, xq, xr, xd, xd2, S * p.I);
    __syncthreads();
    const int grp = lane >> 3, glane = lane & 7;
    for (int j = gw; j < p.H; j += nw) {
        float acc = 0.f;
        #pragma unroll
        for (int step = 0; step < 3; step++) {
            const int s = step * 4 + grp;
            const int sc = min(s, S - 1);  // slots past S-1 are computed on slot S-1 with weight 0
            const bool routed = sc < p.K;
            const Mat& D = routed ? p.down : p.sdown;
            const int e = routed ? min(max(sids[sc], 0), p.E - 1) : 0;  // range was checked in phase A
            const Vec vs{p.f32 ? xs + sc * p.I : nullptr, xq + sc * p.I, xr + sc * p.I, xd + sc * (p.I >> 5),
                         xd2 + sc * (p.I >> 5)};
            acc += (s < S ? swts[sc] : 0.f) * row_dot<IQ>(D, e, j, vs, p.I, glane, 8);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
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
        const FormatInfo fi = visit_format<true>(type, InfoOp{});
        TORCH_CHECK(fi.known, "Bank: unsupported ggml type ", type,
                    " (supported: BF16=30, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21)");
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

// Grid size of the cooperative launch for (device, smem): every block co-resident, so blocks = SMs * blocks
// per SM. Occupancy is queried once per (device, smem). The dynamic smem limit of moe_fused is set whenever
// it differs from the last launch's size on this device.
template <bool IQ>
inline int cooperative_grid(int dev, size_t smem, int64_t smem64, int64_t K, int64_t I) {
    static std::map<std::pair<int, size_t>, int> grids;
    static std::map<int, size_t> attr_smem;  // smem limit currently set on moe_fused, per device
    auto set_attr = [&]() {
        if (attr_smem[dev] == smem) return;
        C10_CUDA_CHECK(cudaFuncSetAttribute(moe_fused<IQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_smem[dev] = smem;
    };
    const auto key = std::make_pair(dev, smem);
    if (grids.count(key) == 0) {
        int max_optin = 0, sms = 0, bpsm = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        TORCH_CHECK(smem64 <= max_optin, "active_moe: K=", K, " and I=", I, " need ", smem64,
                    " bytes of dynamic shared memory (max(H, (K+1)*I) activation slots, see moe_fused), but this device allows ",
                    max_optin, " per block; reduce K or I");
        set_attr();
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, moe_fused<IQ>, THREADS, smem));
        const int grid = sms * bpsm;
        TORCH_CHECK(grid > 0, "kernel does not fit on this device");
        grids[key] = grid;
    }
    set_attr();
    return grids[key];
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

// Checks shared by both entry points, then one launch. ids/wts (ids path) or router/shgate (route path, K routed).
inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_run(
        torch::Tensor x, const std::array<Bank, 3>& routed, const std::array<Bank, 3>* shared,  // nullptr: routed only
        const torch::Tensor* ids, const torch::Tensor* wts, const torch::Tensor* router, const torch::Tensor* shgate,
        int64_t K) {
    const Bank &gate = routed[0], &up = routed[1], &down = routed[2];
    const std::array<Bank, 3>& sh = shared ? *shared : routed;  // routed-only runs never read these
    const Bank &sgate = sh[0], &sup = sh[1], &sdown = sh[2];
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.dim() == 1,
                "x must be a 1-D contiguous fp32 CUDA tensor");
    const int64_t H = gate.cols, I = gate.rows, E = gate.experts;
    TORCH_CHECK(x.size(0) == H, "x must have H = ", H, " entries (gate.cols), got ", x.size(0));
    TORCH_CHECK(up.rows == I && up.cols == H && up.experts == E,
                "up must match gate: [E, I, H] = [", E, ", ", I, ", ", H, "]");
    TORCH_CHECK(down.rows == H && down.cols == I && down.experts == E,
                "down must be [E, H, I] = [", E, ", ", H, ", ", I, "]");
    if (shared) {
        TORCH_CHECK(sgate.experts == 1 && sgate.rows == I && sgate.cols == H,
                    "shared gate must be [I, H] = [", I, ", ", H, "]");
        TORCH_CHECK(sup.experts == 1 && sup.rows == I && sup.cols == H,
                    "shared up must be [I, H] = [", I, ", ", H, "]");
        TORCH_CHECK(sdown.experts == 1 && sdown.rows == H && sdown.cols == I,
                    "shared down must be [H, I] = [", H, ", ", I, "]");
    }
    const int64_t S = K + (shared ? 1 : 0);
    TORCH_CHECK(S <= MAX_SLOTS, "K = ", K, " routed experts", shared ? " plus the shared expert" : "",
                " exceeds the kernel's ", MAX_SLOTS, " slots");
    for (const Bank* b : {&gate, &up, &down, &sgate, &sup, &sdown}) {
        TORCH_CHECK(b->bytes.get_device() == x.get_device(), "all weights must be on the device of x");
    }
    checked_int(H, "H");
    checked_int(I, "I");
    TORCH_CHECK(H % 32 == 0 && I % 32 == 0, "H and I must be multiples of 32 (int8 activation blocks), got ", H, " and ", I);
    const int Ei = checked_int(E, "E");
    const bool route = router != nullptr;
    if (route) {
        TORCH_CHECK(router->is_cuda() && router->is_contiguous() && router->scalar_type() == torch::kFloat32 &&
                    router->dim() == 2 && router->size(0) == E && router->size(1) == H,
                    "router must be a contiguous fp32 CUDA tensor [E, H] = [", E, ", ", H, "]");
        TORCH_CHECK(shgate->is_cuda() && shgate->is_contiguous() && shgate->scalar_type() == torch::kFloat32 &&
                    shgate->numel() == H, "shared_gate must be a contiguous fp32 CUDA tensor with H = ", H, " entries");
        TORCH_CHECK(K <= E, "K = ", K, " routed experts exceeds E = ", E);
    }
    // ids are range-checked on the device (g_moe_err), so the forward path never waits for the GPU.
    // Per activation slot: fp32 value (bf16 rows only), two int8 terms, and two fp32 scales per 32 values.
    const bool f32 = gate.type == T_BF16 || up.type == T_BF16 || down.type == T_BF16 ||
                     sgate.type == T_BF16 || sup.type == T_BF16 || sdown.type == T_BF16;
    const int64_t nf = std::max(H, S * I);
    const int64_t route_bytes = ((4 * (E + 2 * K + 17)) + 15) / 16 * 16;  // see moe_fused for the layout
    const int64_t smem64 = route_bytes + nf * (f32 ? 4 : 0) + nf * 2 + (nf / 32) * 8;
    int dev;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    const size_t smem = (size_t)smem64;
    // The IQ instantiation is used only when a bank holds an IQ type; the Q instantiation is the Q-only kernel.
    const bool iq = iq_type(gate.type) || iq_type(up.type) || iq_type(down.type) || iq_type(sgate.type) ||
                    iq_type(sup.type) || iq_type(sdown.type);
    const int grid = iq ? cooperative_grid<true>(dev, smem, smem64, K, I) : cooperative_grid<false>(dev, smem, smem64, K, I);
    void* kernel = iq ? (void*)moe_fused<true> : (void*)moe_fused<false>;

    auto act = torch::empty({S * I}, x.options());
    auto y = torch::empty({H}, x.options());
    Params p{};
    p.gate = as_mat(gate); p.up = as_mat(up); p.down = as_mat(down);
    p.sgate = as_mat(sgate); p.sup = as_mat(sup); p.sdown = as_mat(sdown);
    p.sgate.expert_stride = p.sup.expert_stride = p.sdown.expert_stride = 0;
    p.x = x.data_ptr<float>();
    p.act = act.data_ptr<float>();
    p.y = y.data_ptr<float>();
    p.K = (int)K; p.S = (int)S; p.H = (int)H; p.I = (int)I; p.E = Ei; p.nf = (int)nf; p.f32 = f32;
    p.route = route; p.route_bytes = (int)route_bytes;
    torch::Tensor lg, out_ids, out_wts;
    if (route) {
        lg = torch::empty({E + 1}, x.options());
        out_ids = torch::empty({K}, x.options().dtype(torch::kInt32));
        out_wts = torch::empty({K + 1}, x.options());
        p.router = router->data_ptr<float>();
        p.shgate = shgate->data_ptr<float>();
        p.lg = lg.data_ptr<float>();
        p.out_ids = out_ids.data_ptr<int>();
        p.out_wts = out_wts.data_ptr<float>();
    } else {
        p.ids = ids->data_ptr<int>();
        p.wts = wts->data_ptr<float>();
    }

    void* args[] = {(void*)&p};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(grid), dim3(THREADS), args, smem,
                                               at::cuda::getCurrentCUDAStream()));
    return {y, out_ids, out_wts};
}

// Ids path: routes given by the caller. Returns y.
inline torch::Tensor moe_forward(torch::Tensor x, std::array<Bank, 3> routed, std::array<Bank, 3> shared,
                                 torch::Tensor ids, torch::Tensor wts) {
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32 && ids.dim() == 1,
                "ids must be a 1-D contiguous int32 CUDA tensor with one expert index per routed slot, got ",
                ids.dim(), " dimensions");
    const int64_t K = ids.size(0);
    TORCH_CHECK(K >= 1, "ids must name at least one routed expert (K >= 1), got K = ", K);
    TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.scalar_type() == torch::kFloat32 && wts.dim() == 1 &&
                wts.size(0) == K + 1, "wts must be a 1-D contiguous fp32 CUDA tensor with K+1 = ", K + 1,
                " entries (the last one is the shared expert)");
    return std::get<0>(moe_run(x, routed, &shared, &ids, &wts, nullptr, nullptr, K));
}

// Routed experts only, for callers that run the shared expert themselves. wts has K entries.
inline torch::Tensor moe_forward_routed(torch::Tensor x, std::array<Bank, 3> routed,
                                        torch::Tensor ids, torch::Tensor wts) {
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32 && ids.dim() == 1 &&
                ids.size(0) >= 1, "ids must be a 1-D contiguous int32 CUDA tensor with K >= 1 expert indices");
    const int64_t K = ids.size(0);
    TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.scalar_type() == torch::kFloat32 && wts.dim() == 1 &&
                wts.size(0) == K, "wts must be a 1-D contiguous fp32 CUDA tensor with K = ", K, " entries");
    return std::get<0>(moe_run(x, routed, nullptr, &ids, &wts, nullptr, nullptr, K));
}

// Route path: the router runs inside the kernel. Returns (y, ids int32 [K], wts fp32 [K+1]); ids and wts are the
// routes the kernel used (sorted by probability, highest first; the shared expert's weight last).
inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_forward_router(
        torch::Tensor x, std::array<Bank, 3> routed, std::array<Bank, 3> shared,
        torch::Tensor router, torch::Tensor shared_gate, int64_t K) {
    TORCH_CHECK(K >= 1, "K must be at least 1 routed expert, got K = ", K);
    return moe_run(x, routed, &shared, nullptr, nullptr, &router, &shared_gate, K);
}
