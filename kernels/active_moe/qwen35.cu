// Qwen3.5-2B-MoE-A1.3B: one decode token (embedding, 24 layers, output head, argmax) in one cooperative
// kernel. Weights are bf16, activations fp32.
// The shapes are compile-time constants of this model; the host constructor checks every tensor against them.
#include "qwen35_common.cuh"
#include <string>
#include <vector>

constexpr int H = 2048, V = 248320, NL = 24;
constexpr int NE = 32, TOPK = 12, EI = 192, SI = 32;                 // experts, routed per token, widths
constexpr int DH = 16, DD = 128, QKV = 3 * H;                        // DeltaNet heads, head width, q|k|v
constexpr int AH = 8, AKV = 2, AD = 256, ROT = 64;                   // attention heads, kv heads, width, rotary dims
constexpr int SMEM_X = 2560;                                         // floats: max(H, TOPK * EI + SI)

struct LayerDesc {
    int attention;                     // 1: full attention, 0: Gated DeltaNet
    const float *ln1, *ln2;            // [H] norm scales (1 + weight)
    // DeltaNet
    const uint8_t *qkv, *z, *beta, *a, *out;
    const float *conv, *dt, *neg_a, *gnorm;   // [QKV, 4], [DH], [DH], [DD]
    float *conv_state, *state;                // [QKV, 3] oldest first; [DH, DD value, DD key]
    // attention
    const uint8_t *qg, *kp, *vp, *op;
    const float *qn, *kn;                     // [AD] norm scales
    __nv_bfloat16 *key_cache, *value_cache;   // [AKV, T, AD]; [AKV, AD, T]
    // MoE
    const uint8_t *router, *gate_up, *down, *shared_gate_up, *shared_down, *shared_gate;
};

struct Step {
    const LayerDesc* layers;
    const uint8_t* embed;              // [V, H], also the output head
    const float* norm;                 // [H] final norm scale
    float *h, *mix, *aux, *col, *scores, *logits, *lg, *act, *shared_act;
    float* best;                       // [grid] per-block best logit
    int* best_id;
    int* token_out;
    int token, pos, max_context;
};

// Four bf16 weights pairs (8 values) times 8 activations at a 16-byte aligned offset.
__device__ __forceinline__ float dot8(const uint8_t* w, const float* x) {
    const uint4 q = *reinterpret_cast<const uint4*>(w);
    const float4 a = *reinterpret_cast<const float4*>(x), b = *reinterpret_cast<const float4*>(x + 4);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&q);
    const float2 w0 = __bfloat1622float2(p[0]), w1 = __bfloat1622float2(p[1]);
    const float2 w2 = __bfloat1622float2(p[2]), w3 = __bfloat1622float2(p[3]);
    return w0.x * a.x + w0.y * a.y + w1.x * a.z + w1.y * a.w + w2.x * b.x + w2.y * b.y + w3.x * b.z + w3.y * b.w;
}

// Warp-wide dot of bf16 row `r` of an [*, n] matrix with x (n a multiple of 8).
__device__ __forceinline__ float row_dot(const uint8_t* m, long long r, int n, const float* x, int lane) {
    const uint8_t* row = m + r * n * 2;
    float acc = 0.f;
    #pragma unroll 4
    for (int i = lane * 8; i < n; i += 256) acc += dot8(row + 2 * i, x + i);
    return group_sum(acc, 32);
}

// xs = RMSNorm(h) * scale, computed by every block for itself.
__device__ void load_norm(const float* h, const float* scale, float* xs, float* red) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < H; i += THREADS) { const float v = h[i]; xs[i] = v; sum += v * v; }
    const float r = rsqrtf(block_reduce(sum, false, red) / H + EPS);
    for (int i = threadIdx.x; i < H; i += THREADS) xs[i] *= r * scale[i];
    __syncthreads();
}

__device__ __forceinline__ float4 l2norm4(const float* p, int lane, float scale) {
    float4 v = *reinterpret_cast<const float4*>(p + 4 * lane);
    const float r = scale * rsqrtf(group_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, 32) + EPS);
    v.x *= r; v.y *= r; v.z *= r; v.w *= r;
    return v;
}

__device__ void delta_mixer(const Step& s, const LayerDesc& l, cg::grid_group& grid, float* xs, float* red,
                            int gw, int nw, int lane, int warp) {
    for (int r = gw; r < QKV + H + 2 * DH; r += nw) {
        if (r < QKV) {
            const float y = row_dot(l.qkv, r, H, xs, lane);
            if (lane == 0) {  // causal depthwise conv over the last 4 projections, then SiLU
                float* c = l.conv_state + 3 * r;
                const float* w = l.conv + 4 * r;
                s.mix[r] = silu(w[0] * c[0] + w[1] * c[1] + w[2] * c[2] + w[3] * y);
                c[0] = c[1]; c[1] = c[2]; c[2] = y;
            }
        } else {
            const uint8_t* m = r < QKV + H ? l.z : r < QKV + H + DH ? l.beta : l.a;
            const int row = r < QKV + H ? r - QKV : (r - QKV - H) % DH;
            const float y = row_dot(m, row, H, xs, lane);
            if (lane == 0) s.aux[r - QKV] = y;
        }
    }
    grid.sync();
    for (int c = gw; c < H; c += nw) {
        const int head = c / DD, j = c % DD;
        const float4 q = l2norm4(s.mix + head * DD, lane, rsqrtf((float)DD));
        const float4 k = l2norm4(s.mix + H + head * DD, lane, 1.f);
        const float beta = sigmoidf(s.aux[H + head]);
        const float decay = expf(log_decay(l.neg_a[head], s.aux[H + DH + head] + l.dt[head]));
        float4* column = reinterpret_cast<float4*>(l.state + (long long)c * DD) + lane;
        float4 st = *column;
        const float y = delta_column(st, k, q, s.mix[2 * H + head * DD + j], decay, beta);
        *column = st;
        if (lane == 0) s.col[c] = y;
    }
    grid.sync();
    // gated RMSNorm per head, one warp per head, every block for itself
    for (int head = warp; head < DH; head += WARPS) {
        const int base = head * DD;
        float sum = 0.f;
        for (int j = lane; j < DD; j += 32) sum += s.col[base + j] * s.col[base + j];
        const float r = rsqrtf(group_sum(sum, 32) / DD + EPS);
        for (int j = lane; j < DD; j += 32) xs[base + j] = s.col[base + j] * r * l.gnorm[j] * silu(s.aux[base + j]);
    }
    __syncthreads();
    for (int r = gw; r < H; r += nw) {
        const float y = row_dot(l.out, r, H, xs, lane);
        if (lane == 0) s.h[r] += y;
    }
    grid.sync();
}

// RMSNorm over one head of AD values (this warp), then the rotary embedding of the first ROT values.
__device__ void head_norm_rope(const float* in, const float* scale, int pos, float* out, int lane) {
    float sum = 0.f;
    for (int i = lane; i < AD; i += 32) sum += in[i] * in[i];
    const float r = rsqrtf(group_sum(sum, 32) / AD + EPS);
    for (int i = lane + ROT; i < AD; i += 32) out[i] = in[i] * r * scale[i];
    float sn, cs;
    sincosf(pos * powf(1e7f, -2.f * lane / ROT), &sn, &cs);  // lane = rotary pair index, ROT / 2 = 32 pairs
    const float x1 = in[lane] * r * scale[lane], x2 = in[lane + 32] * r * scale[lane + 32];
    out[lane] = x1 * cs - x2 * sn;
    out[lane + 32] = x2 * cs + x1 * sn;
}

__device__ void attention_mixer(const Step& s, const LayerDesc& l, cg::grid_group& grid, float* xs, float* red,
                                int gw, int nw, int lane, int warp) {
    constexpr int QG = AH * 2 * AD, KV = AKV * AD;
    float* qg = s.mix;                 // [AH][q AD, gate AD]
    float* kraw = s.mix + QG;
    float* vraw = kraw + KV;
    for (int r = gw; r < QG + 2 * KV; r += nw) {
        const uint8_t* m = r < QG ? l.qg : r < QG + KV ? l.kp : l.vp;
        const int row = r < QG ? r : (r - QG) % KV;
        const float y = row_dot(m, row, H, xs, lane);
        if (lane == 0) s.mix[r] = y;
    }
    grid.sync();
    const int T = s.max_context, n = s.pos + 1;
    static_assert(AH * AD + AKV * AD <= SMEM_X, "queries and one key per kv head must fit");
    if (gw < AKV) {                    // append this token's keys and values to the cache
        float* tmp = xs + AH * AD + gw * AD;
        head_norm_rope(kraw + gw * AD, l.kn, s.pos, tmp, lane);
        __syncwarp();
        for (int i = lane; i < AD; i += 32) {
            l.key_cache[((long long)gw * T + s.pos) * AD + i] = __float2bfloat16(tmp[i]);
            l.value_cache[((long long)gw * AD + i) * T + s.pos] = __float2bfloat16(vraw[gw * AD + i]);
        }
    }
    __syncthreads();
    for (int head = warp; head < AH; head += WARPS) head_norm_rope(qg + head * 2 * AD, l.qn, s.pos, xs + head * AD, lane);
    grid.sync();
    for (long long u = gw; u < (long long)AH * n; u += nw) {
        const int head = (int)(u / n), t = (int)(u % n);
        const __nv_bfloat16* key = l.key_cache + ((long long)(head / (AH / AKV)) * T + t) * AD;
        const float y = row_dot(reinterpret_cast<const uint8_t*>(key), 0, AD, xs + head * AD, lane);
        if (lane == 0) s.scores[(long long)head * T + t] = y * rsqrtf((float)AD);
    }
    grid.sync();
    // shortcut: one warp per head, about n / 32 iterations; split a head over warps if long-context decode matters
    for (int head = gw; head < AH; head += nw) {
        float* p = s.scores + (long long)head * T;
        float m = -INFINITY;
        for (int t = lane; t < n; t += 32) m = fmaxf(m, p[t]);
        m = warp_max(m);
        float sum = 0.f;
        for (int t = lane; t < n; t += 32) { p[t] = expf(p[t] - m); sum += p[t]; }
        const float inv = 1.f / group_sum(sum, 32);
        for (int t = lane; t < n; t += 32) p[t] *= inv;
    }
    grid.sync();
    for (int c = gw; c < H; c += nw) {
        const int head = c / AD, d = c % AD;
        const float* p = s.scores + (long long)head * T;
        const __nv_bfloat16* val = l.value_cache + ((long long)(head / (AH / AKV)) * AD + d) * T;
        float acc = 0.f;
        for (int t = lane; t < n; t += 32) acc += p[t] * __bfloat162float(val[t]);
        acc = group_sum(acc, 32);
        if (lane == 0) s.col[c] = acc * sigmoidf(qg[head * 2 * AD + AD + d]);
    }
    grid.sync();
    for (int i = threadIdx.x; i < H; i += THREADS) xs[i] = s.col[i];
    __syncthreads();
    for (int r = gw; r < H; r += nw) {
        const float y = row_dot(l.op, r, H, xs, lane);
        if (lane == 0) s.h[r] += y;
    }
    grid.sync();
}

__device__ void moe_block(const Step& s, const LayerDesc& l, cg::grid_group& grid, float* xs, float* sprob,
                          float* swts, int* sids, float* red, int* redi, int gw, int nw, int lane) {
    load_norm(s.h, l.ln2, xs, red);
    // router rows, the shared-expert gate, then one gate/up row pair of the shared expert per task
    for (int r = gw; r < NE + 1 + SI; r += nw) {
        if (r <= NE) {
            const float y = r < NE ? row_dot(l.router, r, H, xs, lane) : row_dot(l.shared_gate, 0, H, xs, lane);
            if (lane == 0) s.lg[r] = y;
        } else {
            const int i = r - NE - 1;
            const float g = row_dot(l.shared_gate_up, i, H, xs, lane);
            const float u = row_dot(l.shared_gate_up, SI + i, H, xs, lane);
            if (lane == 0) s.shared_act[i] = silu(g) * u;
        }
    }
    grid.sync();
    Params route{};
    route.K = TOPK; route.E = NE; route.lg = s.lg;
    route_block(route, sprob, swts, sids, red, redi);
    for (int u = gw; u < TOPK * EI; u += nw) {
        const int slot = u / EI, i = u % EI;
        const uint8_t* m = l.gate_up + (long long)sids[slot] * 2 * EI * H * 2;
        const float g = row_dot(m, i, H, xs, lane);
        const float up = row_dot(m, EI + i, H, xs, lane);
        if (lane == 0) s.act[u] = silu(g) * up;
    }
    grid.sync();
    for (int i = threadIdx.x; i < TOPK * EI; i += THREADS) xs[i] = s.act[i];
    for (int i = threadIdx.x; i < SI; i += THREADS) xs[TOPK * EI + i] = s.shared_act[i];
    __syncthreads();
    constexpr int CH = EI / 8;         // 8-value chunks per expert row; lanes share the chunks of all slots
    for (int j = gw; j < H; j += nw) {
        float acc = 0.f;
        for (int c = lane; c < TOPK * CH; c += 32) {
            const int slot = c / CH, off = (c % CH) * 8;
            const uint8_t* row = l.down + ((long long)sids[slot] * H + j) * EI * 2;
            acc += swts[slot] * dot8(row + 2 * off, xs + slot * EI + off);
        }
        if (lane < SI / 8)
            acc += swts[TOPK] * dot8(l.shared_down + (long long)j * SI * 2 + 16 * lane, xs + TOPK * EI + 8 * lane);
        acc = group_sum(acc, 32);
        if (lane == 0) s.h[j] += acc;
    }
    grid.sync();
}

__global__ void __launch_bounds__(THREADS) decode_token(const Step s) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ __align__(16) float smem[];
    float* xs = smem;
    float* sprob = xs + SMEM_X;
    float* swts = sprob + NE;
    int* sids = reinterpret_cast<int*>(swts + TOPK + 1);
    float* red = reinterpret_cast<float*>(sids + TOPK);
    int* redi = reinterpret_cast<int*>(red + WARPS);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * WARPS + warp, nw = gridDim.x * WARPS;

    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(s.embed) + (long long)s.token * H;
    if (blockIdx.x == 0) for (int i = threadIdx.x; i < H; i += THREADS) s.h[i] = __bfloat162float(row[i]);
    grid.sync();
    for (int n = 0; n < NL; n++) {
        const LayerDesc l = s.layers[n];
        load_norm(s.h, l.ln1, xs, red);
        if (l.attention) attention_mixer(s, l, grid, xs, red, gw, nw, lane, warp);
        else delta_mixer(s, l, grid, xs, red, gw, nw, lane, warp);
        moe_block(s, l, grid, xs, sprob, swts, sids, red, redi, gw, nw, lane);
    }
    load_norm(s.h, s.norm, xs, red);
    float best = -INFINITY;
    int id = V;
    for (int v = gw; v < V; v += nw) {
        const float y = row_dot(s.embed, v, H, xs, lane);
        if (lane == 0) { s.logits[v] = y; pair_best(best, id, y, v); }
    }
    if (lane == 0) { red[warp] = best; redi[warp] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < WARPS; w++) pair_best(red[0], redi[0], red[w], redi[w]);
        s.best[blockIdx.x] = red[0];
        s.best_id[blockIdx.x] = redi[0];
    }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float b = s.best[0];
        int i = s.best_id[0];
        for (int g = 1; g < (int)gridDim.x; g++) pair_best(b, i, s.best[g], s.best_id[g]);
        *s.token_out = i;
    }
}

static void check(const torch::Tensor& t, torch::ScalarType type, std::vector<int64_t> shape, const std::string& name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type && t.sizes() == c10::IntArrayRef(shape),
                name, ": expected a contiguous CUDA ", type, " tensor of shape ", c10::IntArrayRef(shape),
                ", got ", t.scalar_type(), " ", t.sizes());
}

// Holds the weights and per-sequence state of the decode kernel. layers[i] maps LayerDesc field names to tensors.
class Decoder {
public:
    Decoder(const std::vector<std::map<std::string, torch::Tensor>>& layers, torch::Tensor embed,
            torch::Tensor norm, int64_t max_context) : max_context_(max_context) {
        TORCH_CHECK((int)layers.size() == NL, "expected ", NL, " layers, got ", layers.size());
        check(embed, torch::kBFloat16, {V, H}, "embed");
        check(norm, torch::kFloat32, {H}, "norm");
        const int64_t T = max_context;
        std::vector<LayerDesc> desc(NL);
        for (int n = 0; n < NL; n++) {
            const auto& m = layers[n];
            LayerDesc& l = desc[n];
            auto get = [&](const char* name, torch::ScalarType type, std::vector<int64_t> shape) {
                auto it = m.find(name);
                TORCH_CHECK(it != m.end(), "layer ", n, " lacks ", name);
                check(it->second, type, shape, "layer " + std::to_string(n) + " " + name);
                held_.push_back(it->second);
                return it->second.data_ptr();
            };
            auto w = [&](const char* name, std::vector<int64_t> shape) {
                return static_cast<const uint8_t*>(get(name, torch::kBFloat16, shape));
            };
            auto f = [&](const char* name, std::vector<int64_t> shape) {
                return static_cast<float*>(get(name, torch::kFloat32, shape));
            };
            l.attention = m.count("qg") ? 1 : 0;
            l.ln1 = f("ln1", {H});
            l.ln2 = f("ln2", {H});
            if (l.attention) {
                l.qg = w("qg", {AH * 2 * AD, H}); l.kp = w("kp", {AKV * AD, H}); l.vp = w("vp", {AKV * AD, H});
                l.op = w("op", {H, AH * AD});
                l.qn = f("qn", {AD}); l.kn = f("kn", {AD});
                l.key_cache = static_cast<__nv_bfloat16*>(get("key_cache", torch::kBFloat16, {AKV, T, AD}));
                l.value_cache = static_cast<__nv_bfloat16*>(get("value_cache", torch::kBFloat16, {AKV, AD, T}));
            } else {
                l.qkv = w("qkv", {QKV, H}); l.z = w("z", {H, H}); l.beta = w("beta", {DH, H});
                l.a = w("a", {DH, H}); l.out = w("out", {H, H});
                l.conv = f("conv", {QKV, 4}); l.dt = f("dt", {DH}); l.neg_a = f("neg_a", {DH});
                l.gnorm = f("gnorm", {DD});
                l.conv_state = f("conv_state", {QKV, 3}); l.state = f("state", {DH, DD, DD});
            }
            l.router = w("router", {NE, H});
            l.gate_up = w("gate_up", {NE, 2 * EI, H});
            l.down = w("down", {NE, H, EI});
            l.shared_gate_up = w("shared_gate_up", {2 * SI, H});
            l.shared_down = w("shared_down", {H, SI});
            l.shared_gate = w("shared_gate", {1, H});
        }
        held_.push_back(embed);
        held_.push_back(norm);
        device_ = embed.get_device();
        const auto dev = embed.device();
        layers_ = torch::empty({(int64_t)(NL * sizeof(LayerDesc))}, torch::dtype(torch::kUInt8).device(dev));
        C10_CUDA_CHECK(cudaMemcpy(layers_.data_ptr(), desc.data(), NL * sizeof(LayerDesc), cudaMemcpyHostToDevice));

        int id, sms, per_sm;
        C10_CUDA_CHECK(cudaGetDevice(&id));
        C10_CUDA_CHECK(cudaFuncSetAttribute(decode_token, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem()));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, decode_token, THREADS, smem()));
        grid_ = sms * per_sm;
        TORCH_CHECK(grid_ > 0, "the decode kernel does not fit on this device");

        const auto fp = torch::dtype(torch::kFloat32).device(dev);
        h_ = torch::empty({H}, fp);
        mix_ = torch::empty({QKV}, fp);
        aux_ = torch::empty({H + 2 * DH}, fp);
        col_ = torch::empty({H}, fp);
        scores_ = torch::empty({AH * T}, fp);
        logits_ = torch::empty({V}, fp);
        lg_ = torch::empty({NE + 1}, fp);
        act_ = torch::empty({TOPK * EI}, fp);
        shared_act_ = torch::empty({SI}, fp);
        best_ = torch::empty({grid_}, fp);
        best_id_ = torch::empty({grid_}, fp.dtype(torch::kInt32));
        token_ = torch::empty({1}, fp.dtype(torch::kInt32));

        p_.layers = reinterpret_cast<const LayerDesc*>(layers_.data_ptr());
        p_.embed = static_cast<const uint8_t*>(embed.data_ptr());
        p_.norm = norm.data_ptr<float>();
        p_.h = h_.data_ptr<float>(); p_.mix = mix_.data_ptr<float>(); p_.aux = aux_.data_ptr<float>();
        p_.col = col_.data_ptr<float>(); p_.scores = scores_.data_ptr<float>();
        p_.logits = logits_.data_ptr<float>(); p_.lg = lg_.data_ptr<float>(); p_.act = act_.data_ptr<float>();
        p_.shared_act = shared_act_.data_ptr<float>(); p_.best = best_.data_ptr<float>();
        p_.best_id = best_id_.data_ptr<int>(); p_.token_out = token_.data_ptr<int>();
        p_.max_context = (int)max_context;
    }

    // Runs the token at position pos. Returns (next token int32 [1], logits fp32 [V]); both are overwritten by
    // the next call. The state of positions 0..pos-1 must already be in the layers' state tensors.
    std::pair<torch::Tensor, torch::Tensor> step(int64_t token, int64_t pos) {
        TORCH_CHECK(token >= 0 && token < V, "token ", token, " is outside the vocabulary");
        TORCH_CHECK(pos >= 0 && pos < max_context_, "position ", pos, " is outside the context of ", max_context_);
        int current;
        C10_CUDA_CHECK(cudaGetDevice(&current));
        TORCH_CHECK(current == device_, "the weights are on GPU ", device_, " but GPU ", current, " is current");
        p_.token = (int)token;
        p_.pos = (int)pos;
        void* args[] = {(void*)&p_};
        C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void*)decode_token, dim3(grid_), dim3(THREADS), args, smem(),
                                                   at::cuda::getCurrentCUDAStream()));
        return {token_, logits_};
    }

private:
    static size_t smem() { return 4 * (SMEM_X + NE + 2 * TOPK + 1 + 2 * WARPS); }
    int64_t max_context_;
    int grid_ = 0, device_ = 0;
    Step p_{};
    std::vector<torch::Tensor> held_;
    torch::Tensor layers_, h_, mix_, aux_, col_, scores_, logits_, lg_, act_, shared_act_, best_, best_id_, token_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    py::class_<Decoder>(m, "Decoder")
        .def(py::init<const std::vector<std::map<std::string, torch::Tensor>>&, torch::Tensor, torch::Tensor, int64_t>(),
             py::arg("layers"), py::arg("embed"), py::arg("norm"), py::arg("max_context"))
        .def("step", &Decoder::step, py::arg("token"), py::arg("pos"));
}
