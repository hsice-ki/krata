// Peak instruction throughput of the current GPU, one kernel per unit and data type.
// Tensor cores: back-to-back mma.sync / mma.sp.sync with register operands (no memory traffic).
// CUDA cores: independent FFMA / HFMA2 / DFMA / DP4A chains.
// Prints one JSON line per test: dense-equivalent TOPS (sparse counts the skipped half, as vendors do).
// Build: nvcc -O3 -std=c++17 -arch=sm_86 -o compute_peak compute_peak.cu
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define ITERS 4096
#define CH 4  // independent accumulator chains per thread (hides mma latency)
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

// ---------------- tensor cores ----------------
// D/C as four 32-bit registers (f32 or s32), A as 4 registers, B as NB registers.
#define MMA4(name, ptx, NB, CT, CC)                                                         \
__global__ void name(float* out) {                                                         \
    uint32_t a0 = threadIdx.x, a1 = a0 * 3u, a2 = a0 ^ 0x5555u, a3 = a0 + 7u;               \
    uint32_t b[4] = {a0 * 5u, a0 + 11u, a0 ^ 0x3333u, a0 * 7u};                             \
    CT c[CH][4] = {};                                                                       \
    for (int it = 0; it < ITERS; it++) {                                                    \
        _Pragma("unroll") for (int k = 0; k < CH; k++) {                                     \
            if constexpr (NB == 2) asm volatile(ptx " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                : "+" CC(c[k][0]), "+" CC(c[k][1]), "+" CC(c[k][2]), "+" CC(c[k][3])        \
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[0]), "r"(b[1]));                \
            else asm volatile(ptx " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;" \
                : "+" CC(c[k][0]), "+" CC(c[k][1]), "+" CC(c[k][2]), "+" CC(c[k][3])        \
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), \
                  "r"(0x44444444u));                                                         \
        }                                                                                   \
    }                                                                                       \
    float s = 0.f;                                                                          \
    for (int k = 0; k < CH; k++) for (int j = 0; j < 4; j++) s += (float)c[k][j];          \
    if (s == 1234.5f) out[0] = s;                                                           \
}
#define CF "f"
#define CR "r"
MMA4(k_f16_f32acc, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", 2, float, CF)
MMA4(k_bf16_f32acc, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", 2, float, CF)
MMA4(k_tf32, "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32", 2, float, CF)
MMA4(k_int8, "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", 2, int, CR)
MMA4(k_int4, "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32", 2, int, CR)
MMA4(k_sp_f16_f32acc, "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32", 4, float, CF)
MMA4(k_sp_int8, "mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32", 4, int, CR)
MMA4(k_sp_int4, "mma.sp.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32", 4, int, CR)

// FP16 accumulate: C/D are two f16x2 registers.
__global__ void k_f16_f16acc(float* out) {
    uint32_t a0 = threadIdx.x, a1 = a0 * 3u, a2 = a0 ^ 0x5555u, a3 = a0 + 7u, b0 = a0 * 5u, b1 = a0 + 11u;
    uint32_t c[CH][2] = {};
    for (int it = 0; it < ITERS; it++) {
        #pragma unroll
        for (int k = 0; k < CH; k++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                         : "+r"(c[k][0]), "+r"(c[k][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    uint32_t s = 0;
    for (int k = 0; k < CH; k++) s ^= c[k][0] ^ c[k][1];
    if (s == 12345u) out[0] = (float)s;
}

// ---------------- CUDA cores ----------------
#define CHAINS 8
__global__ void k_ffma(float* out, float a, float b) {
    float x[CHAINS];
    for (int i = 0; i < CHAINS; i++) x[i] = threadIdx.x + i;
    for (int it = 0; it < ITERS; it++) {
        #pragma unroll
        for (int i = 0; i < CHAINS; i++) x[i] = fmaf(x[i], a, b);
    }
    float s = 0; for (int i = 0; i < CHAINS; i++) s += x[i];
    if (s == 1234.5f) out[0] = s;
}
__global__ void k_hfma2(float* out, float a, float b) {
    __half2 x[CHAINS], ha = __float2half2_rn(a), hb = __float2half2_rn(b);
    for (int i = 0; i < CHAINS; i++) x[i] = __float2half2_rn(threadIdx.x * 1e-3f + i);
    for (int it = 0; it < ITERS; it++) {
        #pragma unroll
        for (int i = 0; i < CHAINS; i++) x[i] = __hfma2(x[i], ha, hb);
    }
    float s = 0; for (int i = 0; i < CHAINS; i++) s += __low2float(x[i]) + __high2float(x[i]);
    if (s == 1234.5f) out[0] = s;
}
__global__ void k_dfma(float* out, float a, float b) {
    double x[CHAINS];
    for (int i = 0; i < CHAINS; i++) x[i] = threadIdx.x + i;
    for (int it = 0; it < ITERS / 16; it++) {  // FP64 is slow: fewer iterations, same per-thread op count used below
        #pragma unroll
        for (int i = 0; i < CHAINS; i++) x[i] = fma(x[i], (double)a, (double)b);
    }
    double s = 0; for (int i = 0; i < CHAINS; i++) s += x[i];
    if (s == 1234.5) out[0] = (float)s;
}
__global__ void k_dp4a(float* out, int a, int b) {
    int x[CHAINS];
    for (int i = 0; i < CHAINS; i++) x[i] = threadIdx.x + i;
    for (int it = 0; it < ITERS; it++) {
        #pragma unroll
        for (int i = 0; i < CHAINS; i++) x[i] = __dp4a(x[i], a, b);
    }
    int s = 0; for (int i = 0; i < CHAINS; i++) s += x[i];
    if (s == 12345) out[0] = (float)s;
}

typedef void (*mma_fn)(float*);
typedef void (*core_fn)(float*, float, float);

static int sms, clock_khz;

static float time_it(void (*launch)(float*), float* out) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    launch(out); cudaDeviceSynchronize();  // warm-up
    float best = 1e30f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(a); launch(out); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
    }
    return best;
}

#define BLOCKS (sms * 32)
#define THREADS 256
static mma_fn g_mma;
static void launch_mma(float* o) { g_mma<<<BLOCKS, THREADS>>>(o); }
static core_fn g_core;
static void launch_core(float* o) { g_core<<<BLOCKS, THREADS>>>(o, 1.0001f, 0.999f); }
static void launch_dp4a(float* o) { k_dp4a<<<BLOCKS, THREADS>>>(o, 0x01010101, 3); }

static void report(const char* unit, const char* name, double ops, float ms) {
    printf("{\"unit\": \"%s\", \"test\": \"%s\", \"tops\": %.3f, \"ms\": %.4f}\n", unit, name, ops / (ms * 1e-3) / 1e12, ms);
}

int main() {
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("{\"device\": \"%s\", \"sms\": %d, \"max_clock_mhz\": %d}\n", p.name, sms, clock_khz / 1000);
    float* out; CK(cudaMalloc(&out, 4));
    const double warps = (double)BLOCKS * THREADS / 32, per_warp = (double)ITERS * CH;

    struct { const char* name; mma_fn f; double ops; } mma[] = {
        {"fp16_fp32acc", k_f16_f32acc, 16 * 8 * 16 * 2}, {"fp16_fp16acc", k_f16_f16acc, 16 * 8 * 16 * 2},
        {"bf16_fp32acc", k_bf16_f32acc, 16 * 8 * 16 * 2}, {"tf32", k_tf32, 16 * 8 * 8 * 2},
        {"int8", k_int8, 16 * 8 * 32 * 2}, {"int4", k_int4, 16 * 8 * 64 * 2},
        {"sparse_fp16_fp32acc", k_sp_f16_f32acc, 16 * 8 * 32 * 2}, {"sparse_int8", k_sp_int8, 16 * 8 * 64 * 2},
        {"sparse_int4", k_sp_int4, 16 * 8 * 128 * 2},
    };
    for (auto& m : mma) {
        g_mma = m.f;
        float ms = time_it(launch_mma, out); CK(cudaGetLastError());
        report("tensor", m.name, warps * per_warp * m.ops, ms);
    }
    const double threads = (double)BLOCKS * THREADS, chain_ops = (double)ITERS * CHAINS;
    g_core = k_ffma;  report("cuda_core", "fp32_ffma", threads * chain_ops * 2, time_it(launch_core, out));
    g_core = k_hfma2; report("cuda_core", "fp16_hfma2", threads * chain_ops * 4, time_it(launch_core, out));
    g_core = k_dfma;  report("cuda_core", "fp64_dfma", threads * chain_ops / 16 * 2, time_it(launch_core, out));
    report("cuda_core", "int8_dp4a", threads * chain_ops * 8, time_it(launch_dp4a, out));
    CK(cudaGetLastError());
    return 0;
}
