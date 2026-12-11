#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Fused HC Post-Combine (res_hc += 2*sigmoid(inject)*block_out) + Grouped RMSNorm (-> xn)
 * + optional inline BlockQ8_1 quantize (-> xn_q8, 0 loop barriers via subgroupShuffle).
 * Eliminates 1 dispatch, 1 full-GPU barrier, and 1 full res_hc R+W pass per layer!
 *
 * Dispatch: gx = hc * M, gy = 1, gz = 1. Wave32 required.
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t res_hc_bda;  /* F32 [M, hc, D] updated in-place */
    uint64_t blk_out_bda; /* F32 [M, D] */
    uint64_t inj_bda;     /* F32 [M, hc] */
    uint64_t w_norm_bda;  /* optional F32 [hc, D] (0 = 1.0) */
    uint64_t xn_bda;      /* F32 [M, hc, D] */
    uint64_t xn_q8_bda;   /* optional BlockQ8_1 [M, hc*D/32] (0 = skip) */
    uint     D;           /* 2048 */
    uint     hc;          /* 4 */
    uint     M;           /* 1..4 */
    float    eps;         /* 1e-6 */
} pc;

shared float s_sg[8];

void main() {
    uint ms = gl_WorkGroupID.x;
    if (ms >= pc.M * pc.hc) return;

    uint m    = ms / pc.hc;
    uint s    = ms % pc.hc;
    uint tid  = gl_LocalInvocationID.x;
    uint base = ms * pc.D;
    uint m_d  = m * pc.D;

    F32Buf RES  = F32Buf(pc.res_hc_bda);
    F32Buf BLK  = F32Buf(pc.blk_out_bda);
    F32Buf INJ  = F32Buf(pc.inj_bda);
    F32Buf WN   = F32Buf(pc.w_norm_bda);
    F32Buf XN   = F32Buf(pc.xn_bda);

    float w_inj = 2.0 * sc_sigmoid(INJ.d[ms]);

    /* Pass 1: post-combine res_hc in-place + cache in VGPR rv[16] + accumulate sum-of-squares */
    float rv[16];
    float ss = 0.0;
    if (pc.D == 2048u) {
        for (uint k = 0u; k < 16u; ++k) {
            uint  i = (k << 7u) + tid;
            float v = RES.d[base + i] + w_inj * BLK.d[m_d + i];
            RES.d[base + i] = v;
            rv[k] = v;
            ss += v * v;
        }
    } else {
        for (uint i = tid; i < pc.D; i += 128u) {
            float v = RES.d[base + i] + w_inj * BLK.d[m_d + i];
            RES.d[base + i] = v;
            ss += v * v;
        }
    }
    ss = subgroupAdd(ss);
    if (subgroupElect()) s_sg[gl_SubgroupID] = ss;
    barrier();

    float total = 0.0;
    for (uint k = 0u; k < gl_NumSubgroups; ++k) total += s_sg[k];
    float inv_rms = inversesqrt(total / float(pc.D) + pc.eps);

    uint w_base = s * pc.D;
    if (pc.xn_q8_bda == 0ul) {
        if (pc.D == 2048u) {
            for (uint k = 0u; k < 16u; ++k) {
                uint  i = (k << 7u) + tid;
                float w = (pc.w_norm_bda != 0ul) ? WN.d[w_base + i] : 1.0;
                XN.d[base + i] = rv[k] * inv_rms * w;
            }
        } else {
            for (uint i = tid; i < pc.D; i += 128u) {
                float w = (pc.w_norm_bda != 0ul) ? WN.d[w_base + i] : 1.0;
                XN.d[base + i] = RES.d[base + i] * inv_rms * w;
            }
        }
        return;
    }

    BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.xn_q8_bda);
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint nb_d = pc.D >> 5u;
    uint qi   = (lane & 7u) * 4u;
    if (pc.D == 2048u) {
        for (uint k = 0u; k < 16u; ++k) {
            uint  off = k << 7u;
            uint  i   = off + tid;
            float w   = (pc.w_norm_bda != 0ul) ? WN.d[w_base + i] : 1.0;
            float yv  = rv[k] * inv_rms * w;
            XN.d[base + i] = yv;
            float amax  = subgroupMax(abs(yv));
            float d     = amax / 127.0;
            float id    = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q     = clamp(int(round(yv * id)), -127, 127);
            int   sum_q = subgroupAdd(q);
            int   q0    = subgroupShuffle(q, qi);
            int   q1    = subgroupShuffle(q, qi + 1u);
            int   q2    = subgroupShuffle(q, qi + 2u);
            int   q3    = subgroupShuffle(q, qi + 3u);
            uint out_blk = ms * 64u + (k << 2u) + sg;
            if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                Q8.b[out_blk].d = sc_to_f16_rte(d);
                Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
            }
        }
        return;
    }
    for (uint off = 0u; off < pc.D; off += 128u) {
        uint i = off + tid;
        float yv = 0.0;
        if (i < pc.D) {
            float w = (pc.w_norm_bda != 0ul) ? WN.d[w_base + i] : 1.0;
            yv = RES.d[base + i] * inv_rms * w;
            XN.d[base + i] = yv;
        }
        float amax  = subgroupMax(abs(yv));
        float d     = amax / 127.0;
        float id    = (d != 0.0) ? (1.0 / d) : 0.0;
        int   q     = clamp(int(round(yv * id)), -127, 127);
        int   sum_q = subgroupAdd(q);
        int   q0    = subgroupShuffle(q, qi);
        int   q1    = subgroupShuffle(q, qi + 1u);
        int   q2    = subgroupShuffle(q, qi + 2u);
        int   q3    = subgroupShuffle(q, qi + 3u);

        uint blk = (off >> 5u) + sg;
        if (blk < nb_d) {
            uint out_blk = ms * nb_d + blk;
            if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                Q8.b[out_blk].d = sc_to_f16_rte(d);
                Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
            }
        }
    }
}
