// Batched prefill kernels of Qwen3.5-2B-MoE-A1.3B. Dense matrix products stay in cuBLAS; these cover the rest:
//   grouped_moe  the 12 routed experts of every token, bf16 tensor cores, tokens grouped by expert
//   norm         RMSNorm of fp32 rows to bf16
//   delta        the Gated DeltaNet between in_proj and out_proj: conv, SiLU, L2 norm, delta rule, gated norm
// Shapes are compile-time constants of this model; the host functions check every tensor against them.
#include "qwen35_common.cuh"
#include <cuda_pipeline.h>
#include <string>
#include <vector>

constexpr int H = 2048, NE = 32, TOPK = 12, EI = 192, DH = 16, DD = 128, QKV = 3 * H;

static void check(const torch::Tensor& t, torch::ScalarType type, std::vector<int64_t> shape, const std::string& name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type && t.sizes() == c10::IntArrayRef(shape),
                name, ": expected a contiguous CUDA ", type, " tensor of shape ", c10::IntArrayRef(shape),
                ", got ", t.scalar_type(), " ", t.sizes());
}

// ---------------------------------------------------------------- grouped expert matrix products

constexpr int KC = 32;                 // input values per stage: two mma k-steps
constexpr int RB = 2 * KC + 16;        // smem bytes per staged row; the pad keeps ldmatrix rows in distinct banks

// Shape of one block: NW warps of 16 output rows each, TILE pairs (tokens of one expert), STAGES smem buffers.
template <bool GU, int NW, int TILE, int STAGES>
struct Shape {
    static constexpr int rows = 16 * NW;
    static constexpr int weight_rows = (GU ? 2 : 1) * rows;
    static constexpr int stage = (weight_rows + TILE) * RB;
    static constexpr int bytes = STAGES * stage;
    static constexpr int threads = 32 * NW;
    static constexpr int tiles_of_rows = (GU ? EI : H) / rows;
};

struct Grouped {
    const __nv_bfloat16* w;            // gate_up [NE, 2 EI, H] or down [NE, H, EI]
    const __nv_bfloat16* in;           // gate_up: tokens [T, H]; down: act [P, EI] in sorted order
    __nv_bfloat16* out;                // gate_up: act [P, EI] sorted order; down: [P, H] in token-slot order
    const int* perm;                   // [P] sorted position -> token * TOPK + slot
    const int* pair_end;               // [NE] one past the last sorted position of each expert
    const float* weight;               // down only: [P] routing weights in token-slot order
};

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const uint8_t* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// d += A (16 x 16, rows are outputs) * B (16 x 8, columns are tokens); bf16 inputs, fp32 accumulate.
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// GU: one block computes Shape::rows intermediate rows (gate rows and up rows of the expert) for one tile and writes
// silu(gate . x) * (up . x). Down: one block computes that many output rows and writes weight * (down . act).
// Block ids run over experts, then output row tiles, then token tiles, so blocks running together share weights in
// L2. The grid is an upper bound: the pair counts are known only on the device, and surplus blocks return at once.
template <bool GU, int NW, int TILE, int STAGES>
__global__ void __launch_bounds__(32 * NW) grouped_kernel(const Grouped g) {
    using S = Shape<GU, NW, TILE, STAGES>;
    constexpr int PARTS = GU ? 2 : 1;                  // weight row groups per output row
    constexpr int RT = S::rows, WROWS = S::weight_rows, K = GU ? H : EI, STAGE = S::stage;
    constexpr int NT = TILE / 8;
    // dynamic shared memory; the name and type are shared with moe_fused of moe_common.cuh
    extern __shared__ __align__(16) float smem[];
    int left = blockIdx.x, e = 0, begin = 0, tiles = 0;
    for (; e < NE; e++) {
        const int n = g.pair_end[e] - begin;
        tiles = (n + TILE - 1) / TILE;
        if (left < tiles * S::tiles_of_rows) break;
        left -= tiles * S::tiles_of_rows;
        begin += n;
    }
    if (e == NE) return;
    const int rt = left / tiles, first = begin + (left % tiles) * TILE;
    const int count = min(TILE, g.pair_end[e] - first);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = lane >> 2, t = lane & 3;

    // Weight rows of the block: [rt * RT, +RT) of the matrix, and for GU the same rows of the up half.
    const __nv_bfloat16* w = g.w + (long long)e * (GU ? 2 * EI : H) * K + (long long)rt * RT * K;

    auto stage = [&](int buffer, int kc) {
        uint8_t* buf = reinterpret_cast<uint8_t*>(smem) + buffer * STAGE;
        for (int idx = tid; idx < (WROWS + TILE) * 4; idx += S::threads) {     // 4 copies of 16 bytes per row
            const int r = idx >> 2, c = idx & 3;
            const void* src;
            bool valid = true;
            if (r < WROWS) {
                const int part = r / RT, i = r % RT;
                src = w + (long long)(part * EI + i) * K + kc * KC + 8 * c;
            } else {
                const int n = r - WROWS;
                valid = n < count;
                const int p = first + (valid ? n : 0);
                const long long src_row = GU ? g.perm[p] / TOPK : p;
                src = g.in + src_row * K + kc * KC + 8 * c;
            }
            __pipeline_memcpy_async(buf + r * RB + 16 * c, src, 16, valid ? 0 : 16);  // zero-fills past the last pair
        }
        __pipeline_commit();
    };

    float acc[PARTS][NT][4] = {};
    constexpr int STEPS = K / KC;
    for (int kc = 0; kc < STAGES - 1 && kc < STEPS; kc++) stage(kc, kc);
    for (int kc = 0; kc < STEPS; kc++) {
        const int next = kc + STAGES - 1;
        if (next < STEPS) stage(next % STAGES, next);
        // every committed copy older than the ones for later steps has landed
        __pipeline_wait_prior(min(STAGES - 1, STEPS - 1 - kc));
        __syncthreads();
        const uint8_t* buf = reinterpret_cast<uint8_t*>(smem) + (kc % STAGES) * STAGE;
        #pragma unroll
        for (int k16 = 0; k16 < 2; k16++) {
            uint32_t a[PARTS][4];
            #pragma unroll
            for (int p = 0; p < PARTS; p++) {
                const int r = p * RT + 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1);
                ldmatrix4(a[p], buf + r * RB + 2 * (16 * k16 + 8 * (lane >> 4)));
            }
            #pragma unroll
            for (int pair = 0; pair < NT / 2; pair++) {          // two n-tiles per ldmatrix
                uint32_t b[4];
                const int n = 16 * pair + (lane & 7) + 8 * (lane >> 4);
                ldmatrix4(b, buf + (WROWS + n) * RB + 2 * (16 * k16 + 8 * ((lane >> 3) & 1)));
                #pragma unroll
                for (int p = 0; p < PARTS; p++) {
                    mma(acc[p][2 * pair], a[p], b[0], b[1]);
                    mma(acc[p][2 * pair + 1], a[p], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int n = 8 * nt + 2 * t + (c & 1);
            if (n >= count) continue;
            const int i = rt * RT + 16 * warp + row + 8 * (c >> 1);
            const int p = first + n;
            if (GU) {
                g.out[(long long)p * EI + i] = __float2bfloat16(silu(acc[0][nt][c]) * acc[PARTS - 1][nt][c]);
            } else {
                const int orig = g.perm[p];
                g.out[(long long)orig * H + i] = __float2bfloat16(g.weight[orig] * acc[0][nt][c]);
            }
        }
    }
}

// Pairs per expert. An id outside [0, NE) is counted for expert 0, so no kernel reads out of bounds.
__device__ __forceinline__ int expert_of(int64_t id) { return id >= 0 && id < NE ? (int)id : 0; }

__global__ void count_kernel(const int64_t* ids, int P, int* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P) atomicAdd(count + expert_of(ids[i]), 1);
}

// count -> each expert's first sorted position (in place) and one past its last.
__global__ void offsets_kernel(int* count, int* end) {
    __shared__ int n[NE];
    const int e = threadIdx.x;
    n[e] = count[e];
    __syncthreads();
    int first = 0;
    for (int i = 0; i < e; i++) first += n[i];
    count[e] = first;
    end[e] = first + n[e];
}

__global__ void place_kernel(const int64_t* ids, int P, int* next, int* perm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P) perm[atomicAdd(next + expert_of(ids[i]), 1)] = i;
}

// out[token] = sum over the token's TOPK pair rows. One warp per 32 output values of one token.
__global__ void __launch_bounds__(256) combine_kernel(const __nv_bfloat16* pair, float* out, int T) {
    const long long total = (long long)T * (H / 32);
    const long long warps = (long long)gridDim.x * (blockDim.x / 32);
    for (long long u = (long long)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); u < total; u += warps) {
        const int token = (int)(u / (H / 32)), col = (int)(u % (H / 32)) * 32 + (threadIdx.x & 31);
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < TOPK; s++) sum += __bfloat162float(pair[((long long)token * TOPK + s) * H + col]);
        out[(long long)token * H + col] = sum;
    }
}

template <bool GU, int NW, int TILE, int STAGES>
static void run_grouped(Grouped g, const torch::Tensor& w, const torch::Tensor& in, torch::Tensor& out, int64_t P,
                        cudaStream_t stream) {
    using S = Shape<GU, NW, TILE, STAGES>;
    g.w = static_cast<const __nv_bfloat16*>(w.data_ptr());
    g.in = static_cast<const __nv_bfloat16*>(in.data_ptr());
    g.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    // at most P / TILE full tiles and one partial tile per expert
    const int64_t blocks = std::min(P / TILE + NE, P) * S::tiles_of_rows;
    auto kernel = grouped_kernel<GU, NW, TILE, STAGES>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, S::bytes));
    kernel<<<(unsigned)blocks, S::threads, S::bytes, stream>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Routed experts of T tokens. x [T, H] bf16, ids int64 [T, TOPK], weights fp32 [T, TOPK] -> fp32 [T, H].
torch::Tensor grouped_moe(torch::Tensor x, torch::Tensor gate_up, torch::Tensor down, torch::Tensor ids,
                          torch::Tensor weights) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0, "grouped_moe: x must be [T, H] with T > 0");
    const int64_t T = x.size(0), P = T * TOPK;
    check(x, torch::kBFloat16, {T, H}, "grouped_moe x");
    check(gate_up, torch::kBFloat16, {NE, 2 * EI, H}, "grouped_moe gate_up");
    check(down, torch::kBFloat16, {NE, H, EI}, "grouped_moe down");
    check(ids, torch::kInt64, {T, TOPK}, "grouped_moe ids");
    check(weights, torch::kFloat32, {T, TOPK}, "grouped_moe weights");

    // counting sort by expert, entirely on the device so the host never waits
    const auto flat = ids.reshape({-1});
    const auto ints = x.options().dtype(torch::kInt32);
    auto perm = torch::empty({P}, ints), pair_end = torch::empty({NE}, ints), cursor = torch::zeros({NE}, ints);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const unsigned grid = (unsigned)((P + 255) / 256);
    count_kernel<<<grid, 256, 0, stream>>>(flat.data_ptr<int64_t>(), (int)P, cursor.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    offsets_kernel<<<1, NE, 0, stream>>>(cursor.data_ptr<int>(), pair_end.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    place_kernel<<<grid, 256, 0, stream>>>(flat.data_ptr<int64_t>(), (int)P, cursor.data_ptr<int>(), perm.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto act = torch::empty({P, EI}, x.options());
    auto pair = torch::empty({P, H}, x.options());
    auto out = torch::empty({T, H}, x.options().dtype(torch::kFloat32));
    Grouped g{};
    g.perm = perm.data_ptr<int>();
    g.weight = weights.data_ptr<float>();
    g.pair_end = pair_end.data_ptr<int>();
    run_grouped<true, 4, 64, 2>(g, gate_up, x, act, P, stream);
    run_grouped<false, 8, 64, 2>(g, down, act, pair, P, stream);
    combine_kernel<<<(unsigned)std::min<int64_t>(T * (H / 32) / 8 + 1, 1024), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(pair.data_ptr()), out.data_ptr<float>(), (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------- RMSNorm

__global__ void __launch_bounds__(256) norm_kernel(const float* in, const float* scale, __nv_bfloat16* out) {
    __shared__ float red[WARPS];
    const float* x = in + (long long)blockIdx.x * H;
    float sum = 0.f;
    float v[H / 256];
    #pragma unroll
    for (int i = 0; i < H / 256; i++) { v[i] = x[threadIdx.x + 256 * i]; sum += v[i] * v[i]; }
    const float r = rsqrtf(block_reduce(sum, false, red) / H + EPS);
    #pragma unroll
    for (int i = 0; i < H / 256; i++) {
        const int k = threadIdx.x + 256 * i;
        out[(long long)blockIdx.x * H + k] = __float2bfloat16(v[i] * r * scale[k]);
    }
}

torch::Tensor rms_norm_rows(torch::Tensor x, torch::Tensor scale) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0, "norm: x must be [T, H] with T > 0");
    check(x, torch::kFloat32, {x.size(0), H}, "norm x");
    check(scale, torch::kFloat32, {H}, "norm scale");
    auto out = torch::empty({x.size(0), H}, x.options().dtype(torch::kBFloat16));
    norm_kernel<<<(unsigned)x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), scale.data_ptr<float>(), static_cast<__nv_bfloat16*>(out.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------- Gated DeltaNet

// Causal depthwise conv over 4 projections, SiLU, and the L2 norm of every q and k head. One warp per
// (CONV_RUN tokens, head, part): parts 0 = q (scaled by 1/sqrt(DD)), 1 = k, 2 = v. It slides over its tokens with
// the last three projections in registers. state [QKV, 3] holds the 3 projections before token 0, oldest first.
constexpr int CONV_RUN = 16;
__global__ void __launch_bounds__(256) conv_kernel(const __nv_bfloat16* raw, const float* state,
        const float* weight, float* q, float* k, float* v, int T) {
    const int lane = threadIdx.x & 31;
    const long long u = (long long)blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (u >= (long long)((T + CONV_RUN - 1) / CONV_RUN) * 3 * DH) return;
    const int begin = (int)(u / (3 * DH)) * CONV_RUN, part = (int)(u % (3 * DH)) / DH, head = (int)(u % DH);
    const int base = part * H + head * DD + lane;      // this lane's channels are base + 32 * i
    float w[DD / 32][4], last[DD / 32][3];
    #pragma unroll
    for (int i = 0; i < DD / 32; i++) {
        const int c = base + 32 * i;
        #pragma unroll
        for (int tap = 0; tap < 4; tap++) w[i][tap] = weight[4 * c + tap];
        #pragma unroll
        for (int back = 0; back < 3; back++) {
            const int src = begin - 3 + back;
            last[i][back] = src >= 0 ? __bfloat162float(raw[(long long)src * QKV + c]) : state[3 * c + src + 3];
        }
    }
    float* out = (part == 0 ? q : part == 1 ? k : v) + head * DD + lane;
    for (int t = begin; t < min(begin + CONV_RUN, T); t++) {
        float y[DD / 32];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < DD / 32; i++) {
            const float x = __bfloat162float(raw[(long long)t * QKV + base + 32 * i]);
            y[i] = silu(w[i][0] * last[i][0] + w[i][1] * last[i][1] + w[i][2] * last[i][2] + w[i][3] * x);
            sum += y[i] * y[i];
            last[i][0] = last[i][1]; last[i][1] = last[i][2]; last[i][2] = x;
        }
        const float r = part == 2 ? 1.f : rsqrtf(group_sum(sum, 32) + EPS) * (part == 0 ? rsqrtf((float)DD) : 1.f);
        #pragma unroll
        for (int i = 0; i < DD / 32; i++) out[(long long)t * H + 32 * i] = y[i] * r;
    }
}

// The new conv state: the last 3 of (state, raw).
__global__ void conv_state_kernel(const __nv_bfloat16* raw, float* state, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QKV) return;
    float next[3];
    for (int i = 0; i < 3; i++) {
        const int src = T - 3 + i;
        next[i] = src >= 0 ? __bfloat162float(raw[(long long)src * QKV + c]) : state[3 * c + src + 3];
    }
    for (int i = 0; i < 3; i++) state[3 * c + i] = next[i];
}

// The delta rule over T tokens. A value column evolves on its own, so a warp owns C columns of one head and walks
// the tokens in order. Its lanes form groups of LK: a group splits the DD key entries of CL columns, and each lane
// keeps its PER = DD / LK entries of those columns in registers. With s the state after token t - 1 (d = decay):
//   delta = beta (v - d k.s),   y = d q.s + (q.k) delta,   s = d s + k delta
// which is the update followed by the read of the new state, with one pass over s.
// a, beta: raw [T, DH] projections.
template <int C, int LK, int AHEAD>
__global__ void __launch_bounds__(256) scan_kernel(const float* q, const float* k, const float* v,
        const float* a, const float* beta, const float* dt, const float* neg_a, float* state, float* out, int T) {
    constexpr int PER = DD / LK, CL = C * LK / 32;
    static_assert(CL >= 1 && CL * 32 == C * LK && DD % C == 0, "C columns must divide over the lane groups");
    const int lane = threadIdx.x & 31, part = lane % LK, group = lane / LK;
    const int w = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (w >= H / C) return;
    const int first = w * C + group * CL, head = first / DD;
    float s[CL][PER];
    #pragma unroll
    for (int c = 0; c < CL; c++)
        #pragma unroll
        for (int i = 0; i < PER; i += 4) {
            const float4 x = *reinterpret_cast<const float4*>(state + (long long)(first + c) * DD + part * PER + i);
            s[c][i] = x.x; s[c][i + 1] = x.y; s[c][i + 2] = x.z; s[c][i + 3] = x.w;
        }
    const float* kp = k + head * DD + part * PER;
    const float* qp = q + head * DD + part * PER;
    // keys and queries of the next AHEAD tokens stay in registers; each slot is refilled right after its use
    float kt[AHEAD][PER], qt[AHEAD][PER];
    auto load = [&](int slot, int t) {
        #pragma unroll
        for (int i = 0; i < PER; i += 4) {
            const float4 x = *reinterpret_cast<const float4*>(kp + (long long)min(t, T - 1) * H + i);
            const float4 y = *reinterpret_cast<const float4*>(qp + (long long)min(t, T - 1) * H + i);
            kt[slot][i] = x.x; kt[slot][i + 1] = x.y; kt[slot][i + 2] = x.z; kt[slot][i + 3] = x.w;
            qt[slot][i] = y.x; qt[slot][i + 1] = y.y; qt[slot][i + 2] = y.z; qt[slot][i + 3] = y.w;
        }
    };
    #pragma unroll
    for (int j = 0; j < AHEAD; j++) load(j, j);
    for (int t0 = 0; t0 < T; t0 += AHEAD) {
      #pragma unroll
      for (int j = 0; j < AHEAD; j++) {
        const int t = t0 + j;
        if (t >= T) break;
        const float decay = __expf(log_decay(neg_a[head], a[t * DH + head] + dt[head]));
        const float b = sigmoidf(beta[t * DH + head]);
        float qk = 0.f;
        #pragma unroll
        for (int i = 0; i < PER; i++) qk += qt[j][i] * kt[j][i];
        qk = group_sum(qk, LK);
        #pragma unroll
        for (int c = 0; c < CL; c++) {
            float ks = 0.f, qs = 0.f;
            #pragma unroll
            for (int i = 0; i < PER; i++) { ks += kt[j][i] * s[c][i]; qs += qt[j][i] * s[c][i]; }
            ks = group_sum(ks, LK);
            qs = group_sum(qs, LK);
            const float d = (v[(long long)t * H + first + c] - decay * ks) * b;
            if (part == 0) out[(long long)t * H + first + c] = decay * qs + qk * d;
            #pragma unroll
            for (int i = 0; i < PER; i++) s[c][i] = decay * s[c][i] + kt[j][i] * d;
        }
        load(j, t + AHEAD);
      }
    }
    #pragma unroll
    for (int c = 0; c < CL; c++)
        #pragma unroll
        for (int i = 0; i < PER; i += 4)
            *reinterpret_cast<float4*>(state + (long long)(first + c) * DD + part * PER + i) =
                make_float4(s[c][i], s[c][i + 1], s[c][i + 2], s[c][i + 3]);
}

// RMSNorm over each head, times the norm weight and SiLU of the gate z. One warp per (token, head).
__global__ void __launch_bounds__(256) gate_kernel(const float* in, const __nv_bfloat16* z, const float* w,
        __nv_bfloat16* out, int T) {
    const int lane = threadIdx.x & 31;
    const long long u = (long long)blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (u >= (long long)T * DH) return;
    const long long base = u * DD;
    float v[DD / 32];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < DD / 32; i++) { v[i] = in[base + 32 * i + lane]; sum += v[i] * v[i]; }
    const float r = rsqrtf(group_sum(sum, 32) / DD + EPS);
    #pragma unroll
    for (int i = 0; i < DD / 32; i++) {
        const long long j = base + 32 * i + lane;
        out[j] = __float2bfloat16(v[i] * r * w[32 * i + lane] * silu(__bfloat162float(z[j])));
    }
}

// raw [T, QKV], z [T, H] bf16; a, beta [T, DH] fp32; conv [QKV, 4]; conv_state [QKV, 3] and state [DH, DD, DD]
// are updated. Returns the out_proj input [T, H] bf16.
template <int C, int LK, int AHEAD>
torch::Tensor delta(torch::Tensor raw, torch::Tensor z, torch::Tensor a, torch::Tensor beta, torch::Tensor conv,
                    torch::Tensor dt, torch::Tensor neg_a, torch::Tensor gnorm, torch::Tensor conv_state,
                    torch::Tensor state) {
    TORCH_CHECK(raw.dim() == 2 && raw.size(0) > 0, "delta: raw must be [T, QKV] with T > 0");
    const int64_t T = raw.size(0);
    check(raw, torch::kBFloat16, {T, QKV}, "delta raw");
    check(z, torch::kBFloat16, {T, H}, "delta z");
    check(a, torch::kFloat32, {T, DH}, "delta a");
    check(beta, torch::kFloat32, {T, DH}, "delta beta");
    check(conv, torch::kFloat32, {QKV, 4}, "delta conv");
    check(dt, torch::kFloat32, {DH}, "delta dt");
    check(neg_a, torch::kFloat32, {DH}, "delta neg_a");
    check(gnorm, torch::kFloat32, {DD}, "delta gnorm");
    check(conv_state, torch::kFloat32, {QKV, 3}, "delta conv_state");
    check(state, torch::kFloat32, {DH, DD, DD}, "delta state");
    const auto fp = raw.options().dtype(torch::kFloat32);
    auto q = torch::empty({T, H}, fp), k = torch::empty({T, H}, fp), v = torch::empty({T, H}, fp);
    auto mixed = torch::empty({T, H}, fp);
    auto out = torch::empty({T, H}, raw.options());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* r = static_cast<const __nv_bfloat16*>(raw.data_ptr());
    conv_kernel<<<(unsigned)(((T + CONV_RUN - 1) / CONV_RUN * 3 * DH + WARPS - 1) / WARPS), 256, 0, stream>>>(
        r, conv_state.data_ptr<float>(), conv.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(),
        v.data_ptr<float>(), (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    conv_state_kernel<<<(QKV + 255) / 256, 256, 0, stream>>>(r, conv_state.data_ptr<float>(), (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    scan_kernel<C, LK, AHEAD><<<(H / C + WARPS - 1) / WARPS, 256, 0, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), beta.data_ptr<float>(),
        dt.data_ptr<float>(), neg_a.data_ptr<float>(), state.data_ptr<float>(), mixed.data_ptr<float>(), (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    gate_kernel<<<(unsigned)((T * DH + WARPS - 1) / WARPS), 256, 0, stream>>>(
        mixed.data_ptr<float>(), static_cast<const __nv_bfloat16*>(z.data_ptr()), gnorm.data_ptr<float>(),
        static_cast<__nv_bfloat16*>(out.data_ptr()), (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.def("grouped_moe", &grouped_moe, py::arg("x"), py::arg("gate_up"), py::arg("down"), py::arg("ids"),
          py::arg("weights"));
    m.def("norm", &rms_norm_rows, py::arg("x"), py::arg("scale"));
    m.def("delta", &delta<4, 16, 2>, py::arg("raw"), py::arg("z"), py::arg("a"), py::arg("beta"), py::arg("conv"),
          py::arg("dt"), py::arg("neg_a"), py::arg("gnorm"), py::arg("conv_state"), py::arg("state"));
}
