// Batched prefill MoE on INT8 tensor cores (mma.sync.m16n8k16.s8), device side only.
// The host side (routing, counting sort, launches) is in prefill_mma.cu.
//
// The batch's (token, slot) pairs are sorted by expert, so each expert's pairs are contiguous. A block computes
// RT = 64 weight rows (4 warps of 16 rows) for one tile of TILE = 32 pairs of one expert. Weight rows are the mma
// M dimension and tokens the N dimension. Each 256-value super-block is staged in shared memory with cp.async,
// then 16 groups of 16 values are multiplied. Quantized weights are unpacked from the same bytes as the per-token
// dp4a path.
//
// Activations are int8 in two terms per value: x ~= X * (RATIO * xq + xr) per 32-value block, X = amax / (127 * RATIO),
// xq the value rounded to int8 and xr the rounding residual in units of X (|xr| <= 127). Each 16-value group takes two
// mma (xq and xr). A group weight is ws * q - wm, with ws = d * scale and wm = dmin * min (Q4_K, Q5_K), wm = 32 * ws
// (Q6_K, whose values are q - 32), wm = 0 (Q8_0). For one row and token:
//   sum_k w x = ws * X * (RATIO * D1 + D2) - wm * cmin,   cmin = X * (RATIO * S1 + S2),
// where D1, D2 are the int32 dots with xq, xr over the group and S1, S2 the sums of xq, xr over the group. X and cmin
// are computed once per (token, group) when the activations are quantized.
//
// Q4_K, Q5_K and Q8_0 use 32-value scale blocks, so their two groups of 16 share ws, wm and X: the two groups' mma
// results accumulate into one (D1, D2) and the scale is applied once per 32 values. Q6_K has a scale per 16 values
// and applies it per group. Activations are staged in halves of a super-block and weights per super-block, with the
// shared memory sized per launch by weight format so 3 to 4 blocks fit per SM.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace pm {

constexpr int RT = 64;                  // weight rows per block: 4 warps x 16
constexpr int TILE = 32;                // pairs per tile (tokens of one expert)
constexpr int NT = TILE / 8;            // mma n-tiles of 8 tokens per tile
constexpr int NTHREADS = 128;
constexpr int RATIO = 254;              // xq carries x / xd; xr the residual in units of xd / RATIO
constexpr int QSTRIDE = 144;            // smem row stride of one token's int8 values (128 + 16 pad: no bank conflicts)
constexpr int SMEM_SC = 2 * TILE * QSTRIDE;               // offset of the group scales
constexpr int SMEM_W = SMEM_SC + TILE * 8 * 8;            // offset of the weight rows (one float2 per token and group)
// ggml type ids of the formats the batched path handles
enum : int { F_Q8_0 = 8, F_Q4_K = 12, F_Q5_K = 13, F_Q6_K = 14 };

#ifndef PM_PAD
#define PM_PAD 0  // timing builds: extra dynamic shared memory to lower occupancy
#endif

// Smem row stride of one staged super-block: a multiple of 4 bytes (16 for cp.async copies), and 4 * odd words
// where it can be, so the 8 rows a warp reads at once fall in different banks.
__host__ __device__ inline int wstride_of(int fmt) {
    return fmt == F_Q8_0 ? 272 : fmt == F_Q4_K ? 144 : fmt == F_Q5_K ? 176 : 216;
}
// Dynamic shared memory of a launch whose weight rows have stride ws: activations, then weight rows, then srow.
__host__ __device__ inline int smem_bytes(int ws) { return SMEM_W + RT * ws + TILE * 4 + PM_PAD; }
static_assert(TILE * 20 % NTHREADS == 0, "activation copies must divide evenly over the threads");


// One weight matrix as the kernel sees it: row r of expert e starts at p + e * es + r * rs. A single-expert
// matrix (the shared expert) has es = 0. fmt is the ggml type id.
struct PMat {
    const uint8_t* p;
    long long es, rs;
    int fmt;
};

// Bytes of one 256-value super-block of a format.
__host__ __device__ inline int sbytes_of(int fmt) {
    return fmt == F_Q8_0 ? 272 : fmt == F_Q4_K ? 144 : fmt == F_Q5_K ? 176 : 210;
}

__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

// 4 bytes at a 4-byte aligned address.
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// 4 bytes at a 2-byte aligned address.
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

// ggml get_scale_min_k4: 6-bit scale and min of sub-block j from the packed 12-byte table.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Four int8 values of group G (16 values, elements 16G..16G+15 of the super-block) for lane part t (elements
// 4t..4t+3 of the group), packed in one word: unsigned 0..63 for K-quants, signed for Q8_0. b is the super-block
// in shared memory.
__device__ __forceinline__ uint32_t word16(int fmt, const uint8_t* b, int G, int t) {
    if (fmt == F_Q8_0) {  // 8 blocks of 32 values, 34 bytes each: fp16 d, 32 int8
        return ld32u(b + 34 * (G >> 1) + 2 + 16 * (G & 1) + 4 * t);
    }
    if (fmt == F_Q4_K || fmt == F_Q5_K) {  // sub-block s = G>>1; sub-blocks 2p and 2p+1 share qs[32p..32p+32)
        const int s = G >> 1;
        uint32_t q = ld32a(b + (fmt == F_Q4_K ? 16 : 48) + 32 * (s >> 1) + 16 * (G & 1) + 4 * t);
        q = (s & 1) ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
        if (fmt == F_Q5_K) q |= ((ld32a(b + 16 + 16 * (G & 1) + 4 * t) >> s) & 0x01010101u) << 4;
        return q;
    }
    // Q6_K: quadrant qd of half n, low nibble from ql (qd < 2) or high nibble (qd >= 2), two high bits from qh
    const int n = G >> 3, qd = (G >> 1) & 3, h = G & 1;
    const uint32_t ql = ld32a(b + 64 * n + 32 * (qd & 1) + 16 * h + 4 * t);
    const uint32_t qh = ld32a(b + 128 + 32 * n + 16 * h + 4 * t);
    const uint32_t lo = (qd >> 1) ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
    return lo | (((qh >> (2 * qd)) & 0x03030303u) << 4);
}

// Scale ws and min wm of group G, weight = ws * q - wm.
__device__ __forceinline__ void scale16(int fmt, const uint8_t* b, int G, float& ws, float& wm) {
    if (fmt == F_Q8_0) {
        ws = h2f(b + 34 * (G >> 1));
        wm = 0.f;
    } else if (fmt == F_Q4_K || fmt == F_Q5_K) {
        const int s = G >> 1;
        int sc, m;
        scale_min_k4(s, b + 4, sc, m);
        ws = h2f(b) * sc;
        wm = h2f(b + 2) * m;
    } else {  // Q6_K: the 16 values of group G share scale G, values are q - 32
        ws = h2f(b + 208) * (float)(int8_t)b[192 + G];
        wm = 32.f * ws;
    }
}

// D[0..3] += A(16x16, row-major, two registers) * B(16x8, one register), int32 accumulate.
__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Accumulates one super-block of a 64-row weight tile into acc for this warp's 16 rows and the tile's 32 tokens.
// acc[nt][0..3] is (row g, token 2t), (row g, token 2t+1), (row g+8, token 2t), (row g+8, token 2t+1) of n-tile nt.
__device__ __forceinline__ void compute_sb(const uint8_t* W, int fmt, const int8_t* sq1, const int8_t* sq2,
                                           const float2* ssc, int wst, int nvalid, int Gb, int w, int g, int t,
                                           float (&acc)[NT][4]) {
    const uint8_t* rlo = W + (16 * w + g) * wst;
    const uint8_t* rhi = rlo + 8 * wst;
    if (fmt == F_Q6_K) {
        #pragma unroll 2
        for (int Gl = 0; Gl < 8; Gl++) {
            const int G = Gb + Gl;  // group of the super-block; Gl is the group within the staged half of the activations
            const uint32_t al = word16(fmt, rlo, G, t), ah = word16(fmt, rhi, G, t);
            float sl, ml, sh, mh;
            scale16(fmt, rlo, G, sl, ml);
            scale16(fmt, rhi, G, sh, mh);
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                if (nt * 8 >= nvalid) break;  // n-tiles past the last token of the tile (uniform over the block)
                const int n = nt * 8 + g;
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sq1 + n * QSTRIDE + 16 * Gl + 4 * t);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(sq2 + n * QSTRIDE + 16 * Gl + 4 * t);
                int d1[4] = {0, 0, 0, 0}, d2[4] = {0, 0, 0, 0};
                mma_s8(d1, al, ah, b1);
                mma_s8(d2, al, ah, b2);
                const float2 s0 = ssc[(nt * 8 + 2 * t) * 8 + Gl];
                const float2 s1 = ssc[(nt * 8 + 2 * t + 1) * 8 + Gl];
                acc[nt][0] += sl * (s0.x * (float)(RATIO * d1[0] + d2[0])) - ml * s0.y;
                acc[nt][1] += sl * (s1.x * (float)(RATIO * d1[1] + d2[1])) - ml * s1.y;
                acc[nt][2] += sh * (s0.x * (float)(RATIO * d1[2] + d2[2])) - mh * s0.y;
                acc[nt][3] += sh * (s1.x * (float)(RATIO * d1[3] + d2[3])) - mh * s1.y;
            }
        }
        return;
    }
    // Q4_K, Q5_K, Q8_0: groups G and G+1 are one 32-value block (same ws, wm, xd, xd2), so both mma accumulate
    // into one (D1, D2) and cmin is the sum of the two groups' cmin.
    #pragma unroll 2
    for (int Gl = 0; Gl < 8; Gl += 2) {
        const int G = Gb + Gl;
        const uint32_t al0 = word16(fmt, rlo, G, t), ah0 = word16(fmt, rhi, G, t);
        const uint32_t al1 = word16(fmt, rlo, G + 1, t), ah1 = word16(fmt, rhi, G + 1, t);
        float sl, ml, sh, mh;
        scale16(fmt, rlo, G, sl, ml);
        scale16(fmt, rhi, G, sh, mh);
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            if (nt * 8 >= nvalid) break;
            const int n = nt * 8 + g;
            const uint32_t b1a = *reinterpret_cast<const uint32_t*>(sq1 + n * QSTRIDE + 16 * Gl + 4 * t);
            const uint32_t b1b = *reinterpret_cast<const uint32_t*>(sq1 + n * QSTRIDE + 16 * (Gl + 1) + 4 * t);
            const uint32_t b2a = *reinterpret_cast<const uint32_t*>(sq2 + n * QSTRIDE + 16 * Gl + 4 * t);
            const uint32_t b2b = *reinterpret_cast<const uint32_t*>(sq2 + n * QSTRIDE + 16 * (Gl + 1) + 4 * t);
            int d1[4] = {0, 0, 0, 0}, d2[4] = {0, 0, 0, 0};
            mma_s8(d1, al0, ah0, b1a);
            mma_s8(d1, al1, ah1, b1b);
            mma_s8(d2, al0, ah0, b2a);
            mma_s8(d2, al1, ah1, b2b);
            // groups G and G+1 are adjacent float2: (X, cmin) of each, X equal
            const float4 s0 = reinterpret_cast<const float4*>(ssc)[(nt * 8 + 2 * t) * 4 + (Gl >> 1)];
            const float4 s1 = reinterpret_cast<const float4*>(ssc)[(nt * 8 + 2 * t + 1) * 4 + (Gl >> 1)];
            const float c0 = s0.y + s0.w, c1 = s1.y + s1.w;
            acc[nt][0] += sl * (s0.x * (float)(RATIO * d1[0] + d2[0])) - ml * c0;
            acc[nt][1] += sl * (s1.x * (float)(RATIO * d1[1] + d2[1])) - ml * c1;
            acc[nt][2] += sh * (s0.x * (float)(RATIO * d1[2] + d2[2])) - mh * c0;
            acc[nt][3] += sh * (s1.x * (float)(RATIO * d1[3] + d2[3])) - mh * c1;
        }
    }
}

__device__ __forceinline__ float warp_max_abs(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float sum16(float v) {
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Quantizes each row of n fp32 values (n a multiple of 32) into two int8 terms per value (q1, q2) and one float4
// per 16 values: (xd, xd2, cmin, 0). One warp per 32-value block, NTHREADS threads per row.
__global__ void quant_rows(const float* __restrict__ src, int n, int8_t* __restrict__ q1,
                           int8_t* __restrict__ q2, float2* __restrict__ sc) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* s = src + (size_t)row * n;
    int8_t* a = q1 + (size_t)row * n;
    int8_t* b = q2 + (size_t)row * n;
    float2* c = sc + (size_t)row * (n / 16);
    for (int blk = warp; blk < n / 32; blk += NTHREADS / 32) {
        const float v = s[32 * blk + lane];
        const float amax = warp_max_abs(fabsf(v));
        const float xd = amax * (1.f / 127.f);
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        const int q = __float2int_rn(v * inv);
        const float r = v - q * xd;
        const int q2v = __float2int_rn(r * (amax > 0.f ? (float)RATIO / xd : 0.f));  // |r| <= xd / 2, so |q2v| <= 127
        a[32 * blk + lane] = (int8_t)q;
        b[32 * blk + lane] = (int8_t)q2v;
        const float s1 = sum16((float)q), s2 = sum16((float)q2v);
        if ((lane & 15) == 0) c[2 * blk + (lane >> 4)] = make_float2(xd * (1.f / RATIO), xd * (1.f / RATIO) * (RATIO * s1 + s2));
    }
}

struct Args {
    PMat gr, gs, ur, us, dr, ds;  // routed (r) and shared (s) gate, up, down
    const int* perm;              // [P] sorted position -> original pair index (token * S + slot)
    const int* pair_off;          // [E+2] first sorted position of each expert (E = shared expert)
    const int* tile_ptr;          // [E+2] first tile of each expert
    const int8_t* q1;             // int8 activations, row length rowlen
    const int8_t* q2;
    const float2* qs;             // (X, cmin) per 16 values of q1/q2, rowlen/16 per row
    const float* wsorted;         // [P] pair weights in sorted order (down only)
    float* out;                   // GU: act [P][outw]; down: out_slot [P][outw] (row of original pair index)
    int E, S, rowlen, outw;
    int wstride;                  // smem row stride of the staged weights (wstride_of of the launch's largest format)
    int shared_launch;            // 1: only the shared expert's tiles (tile ids start at tile_ptr[E]); 0: routed experts only
    int gather;                   // 1: activation row = perm[p] / S (token rows); 0: row = p (sorted rows)
};

// 16-byte asynchronous copy global -> shared (cp.async.cg). valid = false zero-fills the destination.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// Stages super-block rows [0, RT) of a matrix: `base` points at row 0 of the super-block. 16-byte asynchronous
// copies when the super-block is a multiple of 16 bytes (Q4_K, Q5_K, Q8_0); Q6_K blocks are 210 bytes, copied in
// 2-byte units with plain loads.
__device__ __forceinline__ void stage_rows(const uint8_t* base, long long rs, int sbytes, uint8_t* W, int wst, int tid) {
#ifdef PM_NO_LOAD
    return;  // timing build: no weight loads
#endif
    if (sbytes % 16 == 0) {
        const int per = sbytes / 16;
        for (int idx = tid; idx < RT * per; idx += NTHREADS) {
            const int r = idx / per, c = idx - r * per;
            cp_async16(W + r * wst + 16 * c, base + r * rs + 16 * c, true);
        }
    } else {
        const int per = sbytes / 2;
        for (int idx = tid; idx < RT * per; idx += NTHREADS) {
            const int r = idx / per, c = idx - r * per;
            *reinterpret_cast<uint16_t*>(W + r * wst + 2 * c) = *reinterpret_cast<const uint16_t*>(base + r * rs + 2 * c);
        }
    }
}

// One block: rows [rt*RT, rt*RT + RT) of one matrix (GU: gate and up, both; down: down) for one tile of one expert.
// GU: out[p][i] = silu(gate . x) * (up . x). Down: out[orig(p)][i] = wsorted[p] * (down . act).
template <bool GU>
__global__ void __launch_bounds__(NTHREADS) tile_kernel(const Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* sq1 = reinterpret_cast<int8_t*>(smem);
    int8_t* sq2 = sq1 + TILE * QSTRIDE;
    float2* ssc = reinterpret_cast<float2*>(smem + SMEM_SC);
    uint8_t* W = smem + SMEM_W;
    int* srow = reinterpret_cast<int*>(smem + SMEM_W + RT * a.wstride);

    const int nrt = a.outw / RT;  // row tiles of the output (GU: I rows of act; down: H rows)
    const int tb = blockIdx.x / nrt, rt = blockIdx.x - tb * nrt;
    // expert of tile tf: the last e with tile_ptr[e] <= tf (empty experts share their next expert's first tile)
    const int tbase = a.shared_launch ? a.tile_ptr[a.E] : 0;
    const int tf = tb + tbase;
    int lo = 0, hi = a.E + 2;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a.tile_ptr[mid] > tf) hi = mid;
        else lo = mid + 1;
    }
    if (lo == a.E + 2) return;  // tf is past the last tile
    const int e = lo - 1;
    if ((e == a.E) != (a.shared_launch != 0)) return;  // routed launch: no shared tiles, and the reverse
    const int pend = a.pair_off[e + 1];
    const int pstart = a.pair_off[e] + (tf - a.tile_ptr[e]) * TILE;
    const int nvalid = min(TILE, pend - pstart);  // tokens in this tile

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const bool shared = e == a.E;
    const PMat& m1 = GU ? (shared ? a.gs : a.gr) : (shared ? a.ds : a.dr);
    const PMat& m2 = shared ? a.us : a.ur;  // GU only
    const int f1 = m1.fmt, f2 = m2.fmt;
    const int sb1 = sbytes_of(f1), sb2 = sbytes_of(f2);
    const long long e1 = (long long)e * m1.es, e2 = (long long)e * m2.es;
    const int nsb = a.rowlen / 256;

    float acc1[NT][4], acc2[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
        #pragma unroll
        for (int c = 0; c < 4; c++) { acc1[nt][c] = 0.f; acc2[nt][c] = 0.f; }

    // Source row of each pair of the tile (-1 past the end of the expert: zero-filled, contributes nothing).
    if (tid < TILE) {
        const int p = pstart + tid;
        srow[tid] = p < pend ? (a.gather ? a.perm[p] / a.S : p) : -1;
    }

    for (int sb = 0; sb < nsb; sb++) {
        for (int mi = 0; mi < (GU ? 2 : 1); mi++) {
            const PMat& m = mi ? m2 : m1;
            const long long eo = mi ? e2 : e1;
            const int sbm = mi ? sb2 : sb1;
            for (int half = 0; half < 2; half++) {
                __syncthreads();  // srow is ready, and the previous compute is done with the buffers
                // activations of the tile, one half (128 values) of the super-block: 20 copies per token
                // (8 xq, 8 xr, 4 of group scales), all issued at once
                #pragma unroll
                for (int it = 0; it < TILE * 20 / NTHREADS; it++) {
                    const int idx = tid + it * NTHREADS;
                    const int j = idx / 20, c = idx - j * 20;
                    const int src = srow[j];
#ifdef PM_NO_LOAD
                    const bool ok = false;  // timing build: no global reads of activations
#else
                    const bool ok = src >= 0;
#endif
                    const int s = ok ? src : 0;
                    const size_t col = (size_t)sb * 256 + half * 128;
                    if (c < 8) cp_async16(sq1 + j * QSTRIDE + 16 * c, a.q1 + (size_t)s * a.rowlen + col + 16 * c, ok);
                    else if (c < 16)
                        cp_async16(sq2 + j * QSTRIDE + 16 * (c - 8), a.q2 + (size_t)s * a.rowlen + col + 16 * (c - 8), ok);
                    else
                        cp_async16(reinterpret_cast<float4*>(ssc) + j * 4 + (c - 16),
                                   reinterpret_cast<const float4*>(a.qs) + (size_t)s * (a.rowlen / 32) + 8 * sb + 4 * half + (c - 16), ok);
                }
                if (half == 0) stage_rows(m.p + eo + (long long)rt * RT * m.rs + sb * sbm, m.rs, sbm, W, a.wstride, tid);
                cp_wait_all();
                __syncthreads();
#ifndef PM_NO_COMPUTE
                if (mi == 0) compute_sb(W, f1, sq1, sq2, ssc, a.wstride, nvalid, 8 * half, w, g, t, acc1);
                else compute_sb(W, f2, sq1, sq2, ssc, a.wstride, nvalid, 8 * half, w, g, t, acc2);
#endif
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int p = pstart + nt * 8 + 2 * t + (c & 1);
            if (p < pend) {
                const int i = rt * RT + 16 * w + g + 8 * (c >> 1);
                if (GU) {
                    const float gv = acc1[nt][c];
                    a.out[(size_t)p * a.outw + i] = gv / (1.f + expf(-gv)) * acc2[nt][c];
                } else {
                    a.out[(size_t)a.perm[p] * a.outw + i] = a.wsorted[p] * acc1[nt][c];
                }
            }
        }
    }
}

}  // namespace pm
