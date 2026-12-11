// Math shared by the Qwen3.5 decode kernel (qwen35.cu) and the prefill kernels (qwen35_prefill.cu).
#pragma once
#include "moe_common.cuh"

constexpr float EPS = 1e-6f;

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }

// Log decay of the delta rule: neg_a * softplus(x).
__device__ __forceinline__ float log_decay(float neg_a, float x) {
    return neg_a * (log1pf(expf(-fabsf(x))) + fmaxf(x, 0.f));
}

// One token of the delta rule for value column j of one head. s holds this lane's 4 of the key entries of the
// column, k and q its normalized key and query (q already scaled). Returns the output value.
__device__ __forceinline__ float delta_column(float4& s, const float4& k, const float4& q, float v,
                                              float decay, float beta) {
    s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
    const float read = group_sum(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w, 32);
    const float d = (v - read) * beta;
    s.x += k.x * d; s.y += k.y * d; s.z += k.z * d; s.w += k.w * d;
    return group_sum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w, 32);
}
