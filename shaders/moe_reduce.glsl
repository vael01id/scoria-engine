#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU Canonical Rank-Order MoE Reduction + Fused HC Post-Combine (mode 0)
 * AND Fused Hybrid-Q4 Shared Expert SiLU * up * shexp_gate -> BlockQ8_1 (mode 1).
 *
 *   mode = 0: Dispatch gx = ceil(D / 128), gy = M, gz = 1 (Wave32)
 *   mode = 1: Dispatch gx = ceil((D / 32) / 4), gy = M, gz = 1 (Wave32, 4 blocks/WG)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t exp_bda;    /* mode 0: F32 [max_u, M, D]; mode 1: g F32 [M, D] */
    uint64_t shexp_bda;  /* mode 0: F32 [M, D] (0=none); mode 1: u F32 [M, D] */
    uint64_t map_bda;    /* mode 0: U32 [M, top_k]; mode 1: shexp_gate F32 [M] */
    uint64_t res_hc_bda; /* mode 0: F32 [M, hc, D] in-place; mode 1: BlockQ8_1 [M, D/32] */
    uint64_t inj_bda;    /* mode 0: F32 [M, hc] */
    uint     D;          /* mode 0: hidden (2048); mode 1: shared_ff (512) */
    uint     hc;         /* 4 */
    uint     M;          /* 1..4 */
    uint     top_k;      /* 8 */
    uint     mode;       /* 0 or 1 */
    uint     pad0;
} pc;

shared int s_q[128];

void main() {
    uint m = gl_WorkGroupID.y;

    if (pc.mode == 0u) {
        uint i = gl_GlobalInvocationID.x;
        if (i >= pc.D || m >= pc.M) return;

        F32Buf EXP    = F32Buf(pc.exp_bda);
        U32Buf MAP    = U32Buf(pc.map_bda);
        F32Buf RES_HC = F32Buf(pc.res_hc_bda);
        F32Buf INJ    = F32Buf(pc.inj_bda);

        float acc = (pc.shexp_bda != 0ul) ? F32Buf(pc.shexp_bda).d[m * pc.D + i] : 0.0;
        uint map_base = m * pc.top_k;
        for (uint k = 0u; k < pc.top_k; ++k) {
            uint u = MAP.d[map_base + k];
            if (u != 0xFFFFFFFFu) {
                acc += EXP.d[(u * pc.M + m) * pc.D + i];
            }
        }

        uint hc_base  = m * pc.hc * pc.D;
        uint inj_base = m * pc.hc;
        for (uint s = 0u; s < pc.hc; ++s) {
            float w = 2.0 * sc_sigmoid(INJ.d[inj_base + s]);
            RES_HC.d[hc_base + s * pc.D + i] += w * acc;
        }
        return;
    }

    /* mode == 1: Fused shexp SiLU(g) * u * shexp_gate[m] -> BlockQ8_1 (Wave32, 4 blocks/WG) */
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint nb   = pc.D >> 5u;
    uint blk  = gl_WorkGroupID.x * 4u + sg;
    bool valid = (blk < nb && m < pc.M);

    float v = 0.0;
    if (valid) {
        F32Buf G  = F32Buf(pc.exp_bda);
        F32Buf U  = F32Buf(pc.shexp_bda);
        F32Buf SG = F32Buf(pc.map_bda);
        uint idx  = m * pc.D + blk * 32u + lane;
        v = sc_silu(G.d[idx]) * U.d[idx] * SG.d[m];
    }
    float amax  = subgroupMax(abs(v));
    float d     = amax / 127.0;
    float id    = (d != 0.0) ? (1.0 / d) : 0.0;
    int   q     = clamp(int(round(v * id)), -127, 127);
    s_q[tid]    = q;
    int   sum_q = subgroupAdd(q);
    barrier();

    if (valid) {
        BlockQ8_1Buf DST = BlockQ8_1Buf(pc.res_hc_bda);
        uint out_blk = m * nb + blk;
        if (lane < 8u) {
            uint base = sg * 32u + lane * 4u;
            DST.b[out_blk].qs[lane] = sc_pack_i8x4(
                s_q[base], s_q[base + 1u], s_q[base + 2u], s_q[base + 3u]);
        }
        if (lane == 0u) {
            DST.b[out_blk].d = sc_to_f16_rte(d);
            DST.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
        }
    }
}
