#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Fused HC SiLU(lo) + inject extract + Q8_1(lo) in LDS + W_up[hc*D, 256] Q8_0 matvec (100% coalesced,
 * 0 dead lanes!) + Pre-gated stream mean + optional BlockQ8_1 output quantization.
 * Eliminates 3 dispatches, 2 full-GPU barriers, and 64 KiB gate round-trip per HC call!
 *
 * Dispatch: gx = D / 32 (64 WGs for D=2048), gy = 1, gz = 1. Wave32 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 2) const uint MAX_M = 4u;
layout(constant_id = 3) const uint W_Q4K = 0u;

layout(push_constant) uniform Push {
    uint64_t lo_bda;      /* F32 [M, lo_stride] (0..255 = hc_down, 256..259 = inject) */
    uint64_t w_up_bda;    /* BlockQ8_0 [hc * D, 8] */
    uint64_t xn_bda;      /* F32 [M, hc, D] */
    uint64_t out_bda;     /* F32 [M, D] */
    uint64_t out_q8_bda;  /* optional BlockQ8_1 [M, D/32] (0 = skip) */
    uint64_t inject_bda;  /* optional F32 [M, hc] (0 = skip) */
    uint     D;           /* 2048 (multiple of 32) */
    uint     hc;          /* 4 */
    uint     M;           /* 1..4 */
    uint     lo_stride;   /* 260 (with inject) or 256 (head mix) */
} pc;

shared BlockQ8_1 s_lo[4][8];
shared float     s_g[4][4][32];

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;           /* 0..7 */
    uint lane = gl_SubgroupInvocationID; /* 0..31 */
    uint qi   = (lane & 7u) * 4u;

    F32Buf LO = F32Buf(pc.lo_bda);

    /* 1. SiLU(lo[0..255]) -> LDS BlockQ8_1 s_lo[m][0..7] + optional inject extract */
    for (uint m = 0u; m < pc.M; ++m) {
        float v    = sc_silu(LO.d[m * pc.lo_stride + tid]);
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
            F32Buf(pc.inject_bda).d[m * pc.hc + tid] = LO.d[m * pc.lo_stride + 256u + tid];
        }
    }
    barrier();

    /* 2. Coalesced 256-thread W_up Q8_0 matvec (8 lanes/col, 32 cols/WG, 0 dead lanes!) + pre-gated mean */
    uint elem = tid >> 3u; /* 0..31 */
    uint sb   = tid & 7u;  /* 0..7 */
    uint col0 = gl_WorkGroupID.x * 32u;
    uint col  = col0 + elem;

    U32Vec4Buf      WQS = U32Vec4Buf(pc.w_up_bda);
    F16Buf          WD  = F16Buf(pc.w_up_bda + uint64_t(pc.hc * pc.D) * 256ul);
    BlockQ4_KHdrBuf WH  = BlockQ4_KHdrBuf(pc.w_up_bda + uint64_t(pc.hc * pc.D) * 128ul);
    F32Buf          XN  = F32Buf(pc.xn_bda);

    for (uint s = 0u; s < pc.hc; ++s) {
        uint  row = s * pc.D + col;
        uvec4 q0, q1;
        float dw = 0.0, ds = 0.0, ms = 0.0;
        if (W_Q4K != 0u) {
            BlockQ4_KHdr h = WH.b[row];
            uint sc, mn;
            sc_get_scale_min_k4(sb, h.scales, sc, mn);
            ds = float(h.d) * float(sc);
            ms = float(h.dmin) * float(mn);
            uint nsh = (sb & 1u) * 4u;
            uint qi4 = row * 8u + (sb & 6u);
            q0 = (WQS.d[qi4]      >> nsh) & uvec4(0x0F0F0F0Fu);
            q1 = (WQS.d[qi4 + 1u] >> nsh) & uvec4(0x0F0F0F0Fu);
        } else {
            q0 = WQS.d[row * 16u + sb * 2u];
            q1 = WQS.d[row * 16u + sb * 2u + 1u];
            dw = float(WD.d[row * 8u + sb]);
        }

        int i0 = dotPacked4x8EXT(int(q0.x), int(s_lo[0][sb].qs[0])) + dotPacked4x8EXT(int(q0.y), int(s_lo[0][sb].qs[1]))
               + dotPacked4x8EXT(int(q0.z), int(s_lo[0][sb].qs[2])) + dotPacked4x8EXT(int(q0.w), int(s_lo[0][sb].qs[3]))
               + dotPacked4x8EXT(int(q1.x), int(s_lo[0][sb].qs[4])) + dotPacked4x8EXT(int(q1.y), int(s_lo[0][sb].qs[5]))
               + dotPacked4x8EXT(int(q1.z), int(s_lo[0][sb].qs[6])) + dotPacked4x8EXT(int(q1.w), int(s_lo[0][sb].qs[7]));
        float g0 = (W_Q4K != 0u) ? (ds * float(s_lo[0][sb].d) * float(i0) - ms * float(s_lo[0][sb].s))
                                 : (dw * float(s_lo[0][sb].d) * float(i0));
        g0 += subgroupShuffleXor(g0, 1u);
        g0 += subgroupShuffleXor(g0, 2u);
        g0 += subgroupShuffleXor(g0, 4u);

        float g1 = 0.0, g2 = 0.0, g3 = 0.0;
        if (MAX_M > 1u && pc.M > 1u) {
            int i1 = dotPacked4x8EXT(int(q0.x), int(s_lo[1][sb].qs[0])) + dotPacked4x8EXT(int(q0.y), int(s_lo[1][sb].qs[1]))
                   + dotPacked4x8EXT(int(q0.z), int(s_lo[1][sb].qs[2])) + dotPacked4x8EXT(int(q0.w), int(s_lo[1][sb].qs[3]))
                   + dotPacked4x8EXT(int(q1.x), int(s_lo[1][sb].qs[4])) + dotPacked4x8EXT(int(q1.y), int(s_lo[1][sb].qs[5]))
                   + dotPacked4x8EXT(int(q1.z), int(s_lo[1][sb].qs[6])) + dotPacked4x8EXT(int(q1.w), int(s_lo[1][sb].qs[7]));
            g1 = (W_Q4K != 0u) ? (ds * float(s_lo[1][sb].d) * float(i1) - ms * float(s_lo[1][sb].s))
                               : (dw * float(s_lo[1][sb].d) * float(i1));
            g1 += subgroupShuffleXor(g1, 1u);
            g1 += subgroupShuffleXor(g1, 2u);
            g1 += subgroupShuffleXor(g1, 4u);
        }
        if (MAX_M > 2u && pc.M > 2u) {
            int i2 = dotPacked4x8EXT(int(q0.x), int(s_lo[2][sb].qs[0])) + dotPacked4x8EXT(int(q0.y), int(s_lo[2][sb].qs[1]))
                   + dotPacked4x8EXT(int(q0.z), int(s_lo[2][sb].qs[2])) + dotPacked4x8EXT(int(q0.w), int(s_lo[2][sb].qs[3]))
                   + dotPacked4x8EXT(int(q1.x), int(s_lo[2][sb].qs[4])) + dotPacked4x8EXT(int(q1.y), int(s_lo[2][sb].qs[5]))
                   + dotPacked4x8EXT(int(q1.z), int(s_lo[2][sb].qs[6])) + dotPacked4x8EXT(int(q1.w), int(s_lo[2][sb].qs[7]));
            g2 = (W_Q4K != 0u) ? (ds * float(s_lo[2][sb].d) * float(i2) - ms * float(s_lo[2][sb].s))
                               : (dw * float(s_lo[2][sb].d) * float(i2));
            g2 += subgroupShuffleXor(g2, 1u);
            g2 += subgroupShuffleXor(g2, 2u);
            g2 += subgroupShuffleXor(g2, 4u);
        }
        if (MAX_M > 3u && pc.M > 3u) {
            int i3 = dotPacked4x8EXT(int(q0.x), int(s_lo[3][sb].qs[0])) + dotPacked4x8EXT(int(q0.y), int(s_lo[3][sb].qs[1]))
                   + dotPacked4x8EXT(int(q0.z), int(s_lo[3][sb].qs[2])) + dotPacked4x8EXT(int(q0.w), int(s_lo[3][sb].qs[3]))
                   + dotPacked4x8EXT(int(q1.x), int(s_lo[3][sb].qs[4])) + dotPacked4x8EXT(int(q1.y), int(s_lo[3][sb].qs[5]))
                   + dotPacked4x8EXT(int(q1.z), int(s_lo[3][sb].qs[6])) + dotPacked4x8EXT(int(q1.w), int(s_lo[3][sb].qs[7]));
            g3 = (W_Q4K != 0u) ? (ds * float(s_lo[3][sb].d) * float(i3) - ms * float(s_lo[3][sb].s))
                               : (dw * float(s_lo[3][sb].d) * float(i3));
            g3 += subgroupShuffleXor(g3, 1u);
            g3 += subgroupShuffleXor(g3, 2u);
            g3 += subgroupShuffleXor(g3, 4u);
        }

        if (sb == 0u) {
            s_g[0][s][elem] = g0;
            if (MAX_M > 1u && pc.M > 1u) s_g[1][s][elem] = g1;
            if (MAX_M > 2u && pc.M > 2u) s_g[2][s][elem] = g2;
            if (MAX_M > 3u && pc.M > 3u) s_g[3][s][elem] = g3;
        }
    }
    barrier();

    /* 3. Full-wave coalesced XN read + pre-gated mean + F32/BlockQ8_1 emit across sg = 0..M-1 */
    if (sg < pc.M) {
        uint  m   = sg;
        float acc = 0.0;
        for (uint s = 0u; s < pc.hc; ++s) {
            acc += XN.d[(m * pc.hc + s) * pc.D + col0 + lane] * sc_sigmoid(s_g[m][s][lane]);
        }
        float v = acc * (1.0 / float(pc.hc));
        F32Buf(pc.out_bda).d[m * pc.D + col0 + lane] = v;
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
            uint out_blk = m * (pc.D >> 5u) + gl_WorkGroupID.x;
            BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.out_q8_bda);
            if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                Q8.b[out_blk].d = sc_to_f16_rte(d);
                Q8.b[out_blk].s = sc_to_f16_rte(float(sumq) * d);
            }
        }
    }
}
