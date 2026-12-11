#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* MoE Router (F32 2048 -> 256) + Softmax + Top-8 + Renormalize + sigmoid(dot(shexp_gate, x)).
 * Supports M = 1..4 tokens. Dispatch: gx = M, gy = 1, gz = 1. */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t x_bda;            /* F32 [M, K] */
    uint64_t w_router_bda;     /* F32 [n_experts, K] */
    uint64_t w_shexp_gate_bda; /* optional F32 [K] (0 = skip) */
    uint64_t out_ids_bda;      /* U32 [M, top_k] */
    uint64_t out_weights_bda;  /* F32 [M, top_k] */
    uint64_t out_shexp_bda;    /* optional F32 [M] */
    uint     K;                /* 2048 (multiple of 4) */
    uint     n_experts;        /* 256 */
    uint     top_k;            /* 8 */
    uint     M;                /* 1..4 */
    float    weight_scale;     /* 1.0 */
    uint     pad;
} pc;

shared float s_prob[256];
shared float s_red[256];
shared uint  s_idx[256];
shared float s_top_w[16];

void main() {
    uint m   = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (m >= pc.M) return;

    F32Vec4Buf X4 = F32Vec4Buf(pc.x_bda);
    F32Vec4Buf W4 = F32Vec4Buf(pc.w_router_bda);
    uint k4     = pc.K >> 2u;
    uint x_base = m * k4;

    /* 1. Compute router logit for expert = tid (or read precomputed F32 [M, n_experts] when pad != 0) */
    float logit = -3.402823466e+38;
    if (tid < pc.n_experts) {
        if (pc.pad != 0u) {
            logit = F32Buf(pc.w_router_bda).d[m * pc.n_experts + tid];
        } else {
            uint w_base = tid * k4;
            float acc = 0.0;
            for (uint i = 0u; i < k4; ++i) {
                acc += dot(W4.d[w_base + i], X4.d[x_base + i]);
            }
            logit = acc;
        }
    }

    /* 2. Softmax over n_experts */
    s_red[tid] = logit;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] = max(s_red[tid], s_red[tid + s]);
        barrier();
    }
    float max_l = s_red[0];
    barrier();

    float ex = (tid < pc.n_experts) ? exp(logit - max_l) : 0.0;
    s_red[tid] = ex;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        barrier();
    }
    float sum_e = s_red[0];
    s_prob[tid] = (tid < pc.n_experts && sum_e > 0.0) ? (ex / sum_e) : -1.0;
    barrier();

    /* 3. Exact deterministic Top-K (lowest expert ID wins ties) */
    U32Buf OIDS = U32Buf(pc.out_ids_bda);
    F32Buf OW   = F32Buf(pc.out_weights_bda);

    for (uint k = 0u; k < pc.top_k; ++k) {
        s_red[tid] = s_prob[tid];
        s_idx[tid] = tid;
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float a = s_red[tid];
                float b = s_red[tid + s];
                uint ia = s_idx[tid];
                uint ib = s_idx[tid + s];
                if (b > a || (b == a && ib < ia)) {
                    s_red[tid] = b;
                    s_idx[tid] = ib;
                }
            }
            barrier();
        }
        if (tid == 0u) {
            uint  best_id = s_idx[0];
            float best_p  = s_red[0];
            OIDS.d[m * pc.top_k + k] = best_id;
            s_top_w[k]               = best_p;
            s_prob[best_id]          = -1.0;
        }
        barrier();
    }

    if (tid == 0u) {
        float wsum = 0.0;
        for (uint k = 0u; k < pc.top_k; ++k) wsum += s_top_w[k];
        float inv = (wsum > 0.0) ? (pc.weight_scale / wsum) : 0.0;
        for (uint k = 0u; k < pc.top_k; ++k) {
            OW.d[m * pc.top_k + k] = s_top_w[k] * inv;
        }
    }

    /* 4. Optional shared expert gate: sigmoid(dot(w_shexp_gate, x)) */
    if (pc.w_shexp_gate_bda != 0ul && pc.out_shexp_bda != 0ul) {
        F32Vec4Buf WG4 = F32Vec4Buf(pc.w_shexp_gate_bda);
        float acc = 0.0;
        for (uint i = tid; i < k4; i += 256u) {
            acc += dot(WG4.d[i], X4.d[x_base + i]);
        }
        s_red[tid] = acc;
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            barrier();
        }
        if (tid == 0u) {
            F32Buf(pc.out_shexp_bda).d[m] = sc_sigmoid(s_red[0]);
        }
    }
}
