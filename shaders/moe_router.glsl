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
    uint64_t fence_bda;        /* optional Tutti coherent U64 fence (0 = disabled) */
    uint64_t fence_cnt_bda;    /* optional Tutti coherent U32 WG arrival counter */
    uint64_t fence_seq;        /* monotonic sequence written by last WG */
} pc;

layout(buffer_reference, scalar, buffer_reference_align = 8) coherent volatile buffer CoherentU64Buf {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent volatile buffer CoherentU32Buf {
    uint d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent volatile buffer CoherentF32Buf {
    float d[];
};

shared float s_sg[2][16];
shared uint  s_sg_idx[2][16];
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

    /* 2. Softmax over n_experts (Wave32 subgroup reductions: 2 barriers) */
    float sg_max = subgroupMax(logit);
    if (subgroupElect()) s_sg[0][gl_SubgroupID] = sg_max;
    barrier();
    float max_l = s_sg[0][0];
    for (uint i = 1u; i < gl_NumSubgroups; ++i) max_l = max(max_l, s_sg[0][i]);

    float ex = (tid < pc.n_experts) ? exp(logit - max_l) : 0.0;
    float sg_sum = subgroupAdd(ex);
    if (subgroupElect()) s_sg[1][gl_SubgroupID] = sg_sum;
    barrier();
    float sum_e = s_sg[1][0];
    for (uint i = 1u; i < gl_NumSubgroups; ++i) sum_e += s_sg[1][i];
    float prob = (tid < pc.n_experts && sum_e > 0.0) ? (ex / sum_e) : -1.0;

    /* 3. Exact deterministic Top-K (lowest expert ID wins ties, 1 barrier per k) */
    CoherentU32Buf OIDS = CoherentU32Buf(pc.out_ids_bda);
    CoherentF32Buf OW   = CoherentF32Buf(pc.out_weights_bda);

    for (uint k = 0u; k < pc.top_k; ++k) {
        uint  buf       = k & 1u;
        float smax      = subgroupMax(prob);
        uvec4 mask      = subgroupBallot(prob == smax);
        uint  best_lane = subgroupBallotFindLSB(mask);
        uint  best_tid  = subgroupShuffle(tid, best_lane);
        if (subgroupElect()) {
            s_sg[buf][gl_SubgroupID]     = smax;
            s_sg_idx[buf][gl_SubgroupID] = best_tid;
        }
        barrier();
        float win_p  = s_sg[buf][0];
        uint  win_id = s_sg_idx[buf][0];
        for (uint i = 1u; i < gl_NumSubgroups; ++i) {
            float bp = s_sg[buf][i];
            uint  bi = s_sg_idx[buf][i];
            if (bp > win_p || (bp == win_p && bi < win_id)) {
                win_p  = bp;
                win_id = bi;
            }
        }
        if (tid == win_id) prob = -1.0;
        if (tid == 0u) {
            OIDS.d[m * pc.top_k + k] = win_id;
            s_top_w[k]               = win_p;
        }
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
        uint  buf4   = pc.top_k & 1u;
        float sg_acc = subgroupAdd(acc);
        if (subgroupElect()) s_sg[buf4][gl_SubgroupID] = sg_acc;
        barrier();
        if (tid == 0u) {
            float tot = s_sg[buf4][0];
            for (uint i = 1u; i < gl_NumSubgroups; ++i) tot += s_sg[buf4][i];
            CoherentF32Buf(pc.out_shexp_bda).d[m] = sc_sigmoid(tot);
        }
    }

    /* 5. Optional Tutti zero-driver coherent fence (last WG signals CPU via L2-coherent store) */
    if (tid == 0u && pc.fence_bda != 0ul) {
        memoryBarrierBuffer();
        uint done = 1u;
        if (pc.M > 1u && pc.fence_cnt_bda != 0ul) {
            done = atomicAdd(CoherentU32Buf(pc.fence_cnt_bda).d[0], 1u) + 1u;
            if (done == pc.M) {
                CoherentU32Buf(pc.fence_cnt_bda).d[0] = 0u;
            }
        }
        if (done == pc.M) {
            memoryBarrierBuffer();
            CoherentU64Buf(pc.fence_bda).d[0] = pc.fence_seq;
        }
    }
}
