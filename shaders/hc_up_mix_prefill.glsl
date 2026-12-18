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

shared BlockQ8_1 s_lo[64][8];   /* 18.0 KiB */
shared float     s_acc[64][32]; /*  8.0 KiB */
shared float     s_g[16][32];   /*  2.0 KiB -> 28.0 KiB total (2 WGs/CU) */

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

    for (uint m_blk = 0u; m_blk < pc.M; m_blk += 64u) {
        uint M = min(pc.M - m_blk, 64u);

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
        for (uint idx = tid; idx < M * 32u; idx += 256u) {
            s_acc[idx >> 5u][idx & 31u] = 0.0;
        }
        barrier();

        /* 2. Load W_up ONCE per stream s across M <= 64 tokens + coalesced 8-wave XN accumulate */
        for (uint s = 0u; s < pc.hc; ++s) {
            uint  row = s * pc.D + col;
            uvec4 q0  = WQS.d[row * 16u + sb * 2u];
            uvec4 q1  = WQS.d[row * 16u + sb * 2u + 1u];
            float dw  = float(WD.d[row * 8u + sb]);

            for (uint m0 = 0u; m0 < M; m0 += 16u) {
                uint m_cnt = min(16u, M - m0);
                for (uint mm = 0u; mm < m_cnt; ++mm) {
                    uint m = m0 + mm;
                    int im = dotPacked4x8EXT(int(q0.x), int(s_lo[m][sb].qs[0])) + dotPacked4x8EXT(int(q0.y), int(s_lo[m][sb].qs[1]))
                           + dotPacked4x8EXT(int(q0.z), int(s_lo[m][sb].qs[2])) + dotPacked4x8EXT(int(q0.w), int(s_lo[m][sb].qs[3]))
                           + dotPacked4x8EXT(int(q1.x), int(s_lo[m][sb].qs[4])) + dotPacked4x8EXT(int(q1.y), int(s_lo[m][sb].qs[5]))
                           + dotPacked4x8EXT(int(q1.z), int(s_lo[m][sb].qs[6])) + dotPacked4x8EXT(int(q1.w), int(s_lo[m][sb].qs[7]));
                    float gm = dw * float(s_lo[m][sb].d) * float(im);
                    gm += subgroupShuffleXor(gm, 1u);
                    gm += subgroupShuffleXor(gm, 2u);
                    gm += subgroupShuffleXor(gm, 4u);
                    if (sb == 0u) s_g[mm][elem] = sc_sigmoid(gm);
                }
                barrier();

                for (uint mm = sg; mm < m_cnt; mm += 8u) {
                    uint m = m0 + mm;
                    s_acc[m][lane] += XN.d[((m_blk + m) * pc.hc + s) * pc.D + col0 + lane] * s_g[mm][lane];
                }
                barrier();
            }
        }

        /* 3. Full-wave coalesced F32/BlockQ8_1 emit */
        for (uint m = sg; m < M; m += 8u) {
            uint gm_idx = m_blk + m;
            float v = s_acc[m][lane] * inv_hc;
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
        if (m_blk + 64u < pc.M) barrier();
    }
}
