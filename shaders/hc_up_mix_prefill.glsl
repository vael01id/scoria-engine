#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Batched M = 1..64 Fused HC SiLU(lo) + inject extract + Q8_1(lo) in LDS + W_up[hc*D, 256] Q8_0 SOA
 * + Coalesced Pre-gated stream mean + optional BlockQ8_1 output quantization for Prefill Phase A (P3-5).
 * Loads W_up ONCE per M <= 64 tokens (16x fewer DRAM reads than M=4!) and coalesces all XN reads
 * across all 8 Wave32s via 2 KiB s_g[16][32] staging (28.0 KiB total LDS -> 2 WGs/CU).
 * Bit-exact (0.0000e+00) with hc_up_mix.glsl. Dispatch: gx = D / 32, gy = 1, gz = 1. Wave32 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t lo_bda;      /* F32 [M, lo_stride] (0..255 = hc_down, 256..259 = inject) */
    uint64_t w_up_bda;    /* BlockQ8_0 SOA [hc * D, 8] */
    uint64_t xn_bda;      /* F32 [M, hc, D] */
    uint64_t out_bda;     /* F32 [M, D] */
    uint64_t out_q8_bda;  /* optional BlockQ8_1 [M, D/32] (0 = skip) */
    uint64_t inject_bda;  /* optional F32 [M, hc] (0 = skip) */
    uint     D;           /* 2048 (multiple of 32) */
    uint     hc;          /* 4 */
    uint     M;           /* 1..64 */
    uint     lo_stride;   /* 260 (with inject) or 256 (head mix) */
} pc;

shared BlockQ8_1 s_lo[32][8];    /*  9.0 KiB */
shared float     s_g[4][8][32];  /*  4.0 KiB -> 13.0 KiB total (4 WGs/CU!) */

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;           /* 0..7 */
    uint lane = gl_SubgroupInvocationID; /* 0..31 */
    uint qi   = (lane & 7u) * 4u;

    uint elem = tid >> 3u; /* 0..31 */
    uint sb   = tid & 7u;  /* 0..7 */
    uint col0 = gl_WorkGroupID.x * 32u;
    uint col  = col0 + elem;

    U32Vec4Buf WQS = U32Vec4Buf(pc.w_up_bda);
    F16Buf     WD  = F16Buf(pc.w_up_bda + uint64_t(pc.hc * pc.D) * 256ul);
    F32Buf     XN  = F32Buf(pc.xn_bda);
    F32Buf     LO  = F32Buf(pc.lo_bda);
    float inv_hc   = 1.0 / float(pc.hc);

    /* P8-7B: Preload W_up for all hc<=4 streams ONCE outside token loop (8x fewer DRAM reads @ M=512) */
    uvec4 wq0_0 = uvec4(0u), wq1_0 = uvec4(0u); float wdw0 = 0.0;
    uvec4 wq0_1 = uvec4(0u), wq1_1 = uvec4(0u); float wdw1 = 0.0;
    uvec4 wq0_2 = uvec4(0u), wq1_2 = uvec4(0u); float wdw2 = 0.0;
    uvec4 wq0_3 = uvec4(0u), wq1_3 = uvec4(0u); float wdw3 = 0.0;
    {
        uint r0 = col;
        wq0_0 = WQS.d[r0 * 16u + sb * 2u]; wq1_0 = WQS.d[r0 * 16u + sb * 2u + 1u]; wdw0 = float(WD.d[r0 * 8u + sb]);
        if (pc.hc > 1u) {
            uint r1 = pc.D + col;
            wq0_1 = WQS.d[r1 * 16u + sb * 2u]; wq1_1 = WQS.d[r1 * 16u + sb * 2u + 1u]; wdw1 = float(WD.d[r1 * 8u + sb]);
        }
        if (pc.hc > 2u) {
            uint r2 = 2u * pc.D + col;
            wq0_2 = WQS.d[r2 * 16u + sb * 2u]; wq1_2 = WQS.d[r2 * 16u + sb * 2u + 1u]; wdw2 = float(WD.d[r2 * 8u + sb]);
        }
        if (pc.hc > 3u) {
            uint r3 = 3u * pc.D + col;
            wq0_3 = WQS.d[r3 * 16u + sb * 2u]; wq1_3 = WQS.d[r3 * 16u + sb * 2u + 1u]; wdw3 = float(WD.d[r3 * 8u + sb]);
        }
    }

    for (uint m_blk = 0u; m_blk < pc.M; m_blk += 32u) {
        uint M = min(pc.M - m_blk, 32u);

        /* 1. SiLU(lo[0..255]) -> LDS BlockQ8_1 s_lo[m][0..7] + optional inject extract */
        for (uint m = 0u; m < M; ++m) {
            uint gm_idx = m_blk + m;
            float v    = sc_silu(LO.d[gm_idx * pc.lo_stride + tid]);
            float amax = subgroupMax(abs(v));
            float d    = amax / 127.0;
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(v * id)), -127, 127);
            int   sumq = subgroupAdd(q);
            int   q0   = subgroupShuffle(q, qi);
            int   q1   = subgroupShuffle(q, qi + 1u);
            int   q2   = subgroupShuffle(q, qi + 2u);
            int   q3   = subgroupShuffle(q, qi + 3u);
            if (lane < 8u) s_lo[m][sg].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                s_lo[m][sg].d = sc_to_f16_rte(d);
                s_lo[m][sg].s = sc_to_f16_rte(float(sumq) * d);
            }
            if (gl_WorkGroupID.x == 0u && pc.inject_bda != 0ul && tid < pc.hc) {
                F32Buf(pc.inject_bda).d[gm_idx * pc.hc + tid] = LO.d[gm_idx * pc.lo_stride + 256u + tid];
            }
        }
        barrier();

        /* 2. All streams in registers + zero s_acc LDS RMW + 8-token batched XN/Q8_1 emit */
        for (uint m0 = 0u; m0 < M; m0 += 8u) {
            uint m_cnt = min(8u, M - m0);
            for (uint mm = 0u; mm < m_cnt; ++mm) {
                uint m  = m0 + mm;
                int  x0 = int(s_lo[m][sb].qs[0]), x1 = int(s_lo[m][sb].qs[1]);
                int  x2 = int(s_lo[m][sb].qs[2]), x3 = int(s_lo[m][sb].qs[3]);
                int  x4 = int(s_lo[m][sb].qs[4]), x5 = int(s_lo[m][sb].qs[5]);
                int  x6 = int(s_lo[m][sb].qs[6]), x7 = int(s_lo[m][sb].qs[7]);
                float xd = float(s_lo[m][sb].d);

                int i0 = dotPacked4x8EXT(int(wq0_0.x), x0) + dotPacked4x8EXT(int(wq0_0.y), x1)
                       + dotPacked4x8EXT(int(wq0_0.z), x2) + dotPacked4x8EXT(int(wq0_0.w), x3)
                       + dotPacked4x8EXT(int(wq1_0.x), x4) + dotPacked4x8EXT(int(wq1_0.y), x5)
                       + dotPacked4x8EXT(int(wq1_0.z), x6) + dotPacked4x8EXT(int(wq1_0.w), x7);
                float g0 = wdw0 * xd * float(i0);
                g0 += subgroupShuffleXor(g0, 1u); g0 += subgroupShuffleXor(g0, 2u); g0 += subgroupShuffleXor(g0, 4u);
                if (sb == 0u) s_g[0][mm][elem] = sc_sigmoid(g0);

                if (pc.hc > 1u) {
                    int i1 = dotPacked4x8EXT(int(wq0_1.x), x0) + dotPacked4x8EXT(int(wq0_1.y), x1)
                           + dotPacked4x8EXT(int(wq0_1.z), x2) + dotPacked4x8EXT(int(wq0_1.w), x3)
                           + dotPacked4x8EXT(int(wq1_1.x), x4) + dotPacked4x8EXT(int(wq1_1.y), x5)
                           + dotPacked4x8EXT(int(wq1_1.z), x6) + dotPacked4x8EXT(int(wq1_1.w), x7);
                    float g1 = wdw1 * xd * float(i1);
                    g1 += subgroupShuffleXor(g1, 1u); g1 += subgroupShuffleXor(g1, 2u); g1 += subgroupShuffleXor(g1, 4u);
                    if (sb == 0u) s_g[1][mm][elem] = sc_sigmoid(g1);
                }
                if (pc.hc > 2u) {
                    int i2 = dotPacked4x8EXT(int(wq0_2.x), x0) + dotPacked4x8EXT(int(wq0_2.y), x1)
                           + dotPacked4x8EXT(int(wq0_2.z), x2) + dotPacked4x8EXT(int(wq0_2.w), x3)
                           + dotPacked4x8EXT(int(wq1_2.x), x4) + dotPacked4x8EXT(int(wq1_2.y), x5)
                           + dotPacked4x8EXT(int(wq1_2.z), x6) + dotPacked4x8EXT(int(wq1_2.w), x7);
                    float g2 = wdw2 * xd * float(i2);
                    g2 += subgroupShuffleXor(g2, 1u); g2 += subgroupShuffleXor(g2, 2u); g2 += subgroupShuffleXor(g2, 4u);
                    if (sb == 0u) s_g[2][mm][elem] = sc_sigmoid(g2);
                }
                if (pc.hc > 3u) {
                    int i3 = dotPacked4x8EXT(int(wq0_3.x), x0) + dotPacked4x8EXT(int(wq0_3.y), x1)
                           + dotPacked4x8EXT(int(wq0_3.z), x2) + dotPacked4x8EXT(int(wq0_3.w), x3)
                           + dotPacked4x8EXT(int(wq1_3.x), x4) + dotPacked4x8EXT(int(wq1_3.y), x5)
                           + dotPacked4x8EXT(int(wq1_3.z), x6) + dotPacked4x8EXT(int(wq1_3.w), x7);
                    float g3 = wdw3 * xd * float(i3);
                    g3 += subgroupShuffleXor(g3, 1u); g3 += subgroupShuffleXor(g3, 2u); g3 += subgroupShuffleXor(g3, 4u);
                    if (sb == 0u) s_g[3][mm][elem] = sc_sigmoid(g3);
                }
            }
            barrier();

            if (sg < m_cnt) {
                uint  gm_idx = m_blk + m0 + sg;
                uint  xb     = gm_idx * pc.hc * pc.D + col0 + lane;
                float acc    = XN.d[xb] * s_g[0][sg][lane];
                if (pc.hc > 1u) acc += XN.d[xb + pc.D]      * s_g[1][sg][lane];
                if (pc.hc > 2u) acc += XN.d[xb + 2u * pc.D] * s_g[2][sg][lane];
                if (pc.hc > 3u) acc += XN.d[xb + 3u * pc.D] * s_g[3][sg][lane];
                float v = acc * inv_hc;
                F32Buf(pc.out_bda).d[gm_idx * pc.D + col0 + lane] = v;
                if (pc.out_q8_bda != 0ul) {
                    float amax = subgroupMax(abs(v));
                    float d    = amax / 127.0;
                    float id   = (d != 0.0) ? (1.0 / d) : 0.0;
                    int   q    = clamp(int(round(v * id)), -127, 127);
                    int   sumq = subgroupAdd(q);
                    int   q0   = subgroupShuffle(q, qi);
                    int   q1   = subgroupShuffle(q, qi + 1u);
                    int   q2   = subgroupShuffle(q, qi + 2u);
                    int   q3   = subgroupShuffle(q, qi + 3u);
                    uint out_blk = gm_idx * (pc.D >> 5u) + gl_WorkGroupID.x;
                    BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.out_q8_bda);
                    if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
                    if (lane == 0u) {
                        Q8.b[out_blk].d = sc_to_f16_rte(d);
                        Q8.b[out_blk].s = sc_to_f16_rte(float(sumq) * d);
                    }
                }
            }
            if (m0 + 8u < M || m_blk + 32u < pc.M) barrier();
        }
    }
}
