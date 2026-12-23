#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Zero-LDS routed/shared expert SwiGLU shader (STAGE 0 & STAGE 1 only) with 32-bit VALU register
 * IQ4NL LUT, unrolled K=2048 Stage 0, and load-once M=1..4 amortization.
 *
 *   EXP_CLASS = 0: Class A (L3..32)         gate=IQ4_XS, up=IQ4_XS, down=Q4_K
 *   EXP_CLASS = 1: Class B (L0..2, L33..39) gate=Q5_K,   up=Q5_K,   down=Q5_K
 *   EXP_CLASS = 2: Class C (L40 MTP)        gate=Q8_0,   up=Q8_0,   down=Q8_0
 *   EXP_CLASS = 3: Class C-Q4K (L40 MTP)    gate=Q4_K,   up=Q4_K,   down=Q4_K
 *   EXP_CLASS = 4: HOBBIT Q2_K shadow       gate=Q2_K,   up=Q2_K,   down=Q2_K
 *   EXP_CLASS = 5: KBVQ-MoE 2.25-bpw VQ     gate=KBVQ,   up=KBVQ,   down=KBVQ
 *   EXP_CLASS = 6: Q3_S 3.50-bpw shadow     gate=Q3_S,   up=Q3_S,   down=Q3_S
 */
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint EXP_CLASS = 0u;
layout(constant_id = 1) const uint STAGE     = 0u;
layout(constant_id = 2) const uint MAX_M     = 4u;

shared uint s_cb[1024];

struct ExpDesc {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint     M;
    uint     pad;
    float    rw0;
    float    rw1;
    float    rw2;
    float    rw3;
}; /* 80 bytes */

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer ExpDescBuf {
    ExpDesc d[];
};

layout(push_constant) uniform Push {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t out_bda;
    uint     hidden;
    uint     ff_dim;
    uint     M;
    uint     accum;
    float    rw0;
    float    rw1;
    float    rw2;
    float    rw3;
} pc;

int sc_dot_u4_q8(uvec4 r0, uvec4 r1, BlockQ8_1 x) {
    return dotPacked4x8EXT(int(r0.x), int(x.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x.qs[1]))
         + dotPacked4x8EXT(int(r0.z), int(x.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x.qs[3]))
         + dotPacked4x8EXT(int(r1.x), int(x.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x.qs[5]))
         + dotPacked4x8EXT(int(r1.z), int(x.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x.qs[7]));
}

void dot_q4k_q5k_pair_m4(
    uint64_t w_bda, uint row, uint pair, uint n_blk, uint n_sb, uint M, BlockQ8_1Buf X,
    out float a0, out float a1, out float a2, out float a3
) {
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0;
    uint blk = row * n_blk + (pair >> 2u);
    uint is0 = (pair & 3u) << 1u;
    uint is1 = is0 | 1u;
    uint sb0 = pair << 1u;
    uint sb1 = sb0 | 1u;
    U32Vec4Buf W4 = U32Vec4Buf(w_bda);
    float dw, dmin;
    uint sc0, mn0, sc1, mn1;
    uvec4 lo0, lo1, hi0, hi1;
    if (EXP_CLASS == 1u) {
        BlockQ5_KBuf W5 = BlockQ5_KBuf(w_bda);
        dw   = float(W5.b[blk].d);
        dmin = float(W5.b[blk].dmin);
        sc_get_scale_min_k4(is0, W5.b[blk].scales, sc0, mn0);
        sc_get_scale_min_k4(is1, W5.b[blk].scales, sc1, mn1);
        uint h4_idx = blk * 11u + 1u;
        uint q4_idx = blk * 11u + 3u + is0;
        uvec4 qh0 = W4.d[h4_idx];
        uvec4 qh1 = W4.d[h4_idx + 1u];
        uvec4 qs0 = W4.d[q4_idx];
        uvec4 qs1 = W4.d[q4_idx + 1u];
        lo0 = (qs0 & uvec4(0x0F0F0F0Fu)) | (((qh0 >> is0) & uvec4(0x01010101u)) << 4u);
        lo1 = (qs1 & uvec4(0x0F0F0F0Fu)) | (((qh1 >> is0) & uvec4(0x01010101u)) << 4u);
        hi0 = ((qs0 >> 4u) & uvec4(0x0F0F0F0Fu)) | (((qh0 >> is1) & uvec4(0x01010101u)) << 4u);
        hi1 = ((qs1 >> 4u) & uvec4(0x0F0F0F0Fu)) | (((qh1 >> is1) & uvec4(0x01010101u)) << 4u);
    } else {
        BlockQ4_KBuf W = BlockQ4_KBuf(w_bda);
        dw   = float(W.b[blk].d);
        dmin = float(W.b[blk].dmin);
        sc_get_scale_min_k4(is0, W.b[blk].scales, sc0, mn0);
        sc_get_scale_min_k4(is1, W.b[blk].scales, sc1, mn1);
        uint q4_idx = blk * 9u + 1u + is0;
        uvec4 raw0 = W4.d[q4_idx];
        uvec4 raw1 = W4.d[q4_idx + 1u];
        lo0 = raw0 & uvec4(0x0F0F0F0Fu);
        lo1 = raw1 & uvec4(0x0F0F0F0Fu);
        hi0 = (raw0 >> 4u) & uvec4(0x0F0F0F0Fu);
        hi1 = (raw1 >> 4u) & uvec4(0x0F0F0F0Fu);
    }
    float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
    float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);
    BlockQ8_1 xl0 = X.b[sb0];
    BlockQ8_1 xh0 = X.b[sb1];
    a0 = (ds0 * float(xl0.d) * float(sc_dot_u4_q8(lo0, lo1, xl0)) - ms0 * float(xl0.s))
       + (ds1 * float(xh0.d) * float(sc_dot_u4_q8(hi0, hi1, xh0)) - ms1 * float(xh0.s));
    if (MAX_M > 1u && M > 1u) {
        BlockQ8_1 xl1 = X.b[n_sb + sb0];
        BlockQ8_1 xh1 = X.b[n_sb + sb1];
        a1 = (ds0 * float(xl1.d) * float(sc_dot_u4_q8(lo0, lo1, xl1)) - ms0 * float(xl1.s))
           + (ds1 * float(xh1.d) * float(sc_dot_u4_q8(hi0, hi1, xh1)) - ms1 * float(xh1.s));
    }
    if (MAX_M > 2u && M > 2u) {
        BlockQ8_1 xl2 = X.b[2u * n_sb + sb0];
        BlockQ8_1 xh2 = X.b[2u * n_sb + sb1];
        a2 = (ds0 * float(xl2.d) * float(sc_dot_u4_q8(lo0, lo1, xl2)) - ms0 * float(xl2.s))
           + (ds1 * float(xh2.d) * float(sc_dot_u4_q8(hi0, hi1, xh2)) - ms1 * float(xh2.s));
    }
    if (MAX_M > 3u && M > 3u) {
        BlockQ8_1 xl3 = X.b[3u * n_sb + sb0];
        BlockQ8_1 xh3 = X.b[3u * n_sb + sb1];
        a3 = (ds0 * float(xl3.d) * float(sc_dot_u4_q8(lo0, lo1, xl3)) - ms0 * float(xl3.s))
           + (ds1 * float(xh3.d) * float(sc_dot_u4_q8(hi0, hi1, xh3)) - ms1 * float(xh3.s));
    }
}

void dot_q4k_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    BlockQ4_KBuf W  = BlockQ4_KBuf(w_bda);
    U32Vec4Buf   W4 = U32Vec4Buf(w_bda);
    uint blk = row * n_blk + (sb >> 3u);
    uint is  = sb & 7u;
    float dw   = float(W.b[blk].d);
    float dmin = float(W.b[blk].dmin);
    uint sc, mn;
    sc_get_scale_min_k4(is, W.b[blk].scales, sc, mn);
    float ds = dw * float(sc);
    float ms = dmin * float(mn);
    uint nsh    = (is & 1u) * 4u;
    uint q4_idx = blk * 9u + 1u + (is & 6u);

    uvec4 r0 = (W4.d[q4_idx]      >> nsh) & uvec4(0x0F0F0F0Fu);
    uvec4 r1 = (W4.d[q4_idx + 1u] >> nsh) & uvec4(0x0F0F0F0Fu);

    int d0 = dotPacked4x8EXT(int(r0.x), int(x0.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x0.qs[1]))
           + dotPacked4x8EXT(int(r0.z), int(x0.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x0.qs[3]))
           + dotPacked4x8EXT(int(r1.x), int(x0.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x0.qs[5]))
           + dotPacked4x8EXT(int(r1.z), int(x0.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x0.qs[7]));
    a0 += ds * float(x0.d) * float(d0) - ms * float(x0.s);
    if (MAX_M > 1u && M > 1u) {
        int d1 = dotPacked4x8EXT(int(r0.x), int(x1.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x1.qs[1]))
               + dotPacked4x8EXT(int(r0.z), int(x1.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x1.qs[3]))
               + dotPacked4x8EXT(int(r1.x), int(x1.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x1.qs[5]))
               + dotPacked4x8EXT(int(r1.z), int(x1.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x1.qs[7]));
        a1 += ds * float(x1.d) * float(d1) - ms * float(x1.s);
    }
    if (MAX_M > 2u && M > 2u) {
        int d2 = dotPacked4x8EXT(int(r0.x), int(x2.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x2.qs[1]))
               + dotPacked4x8EXT(int(r0.z), int(x2.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x2.qs[3]))
               + dotPacked4x8EXT(int(r1.x), int(x2.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x2.qs[5]))
               + dotPacked4x8EXT(int(r1.z), int(x2.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x2.qs[7]));
        a2 += ds * float(x2.d) * float(d2) - ms * float(x2.s);
    }
    if (MAX_M > 3u && M > 3u) {
        int d3 = dotPacked4x8EXT(int(r0.x), int(x3.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x3.qs[1]))
               + dotPacked4x8EXT(int(r0.z), int(x3.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x3.qs[3]))
               + dotPacked4x8EXT(int(r1.x), int(x3.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x3.qs[5]))
               + dotPacked4x8EXT(int(r1.z), int(x3.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x3.qs[7]));
        a3 += ds * float(x3.d) * float(d3) - ms * float(x3.s);
    }
}

float dot_q2k_sub_x(
    uint q0, uint q1, uint q2, uint q3,
    uint q4, uint q5, uint q6, uint q7,
    float ds0, float ds1, float ms0, float ms1,
    BlockQ8_1 x
) {
    int d0 = dotPacked4x8EXT(int(q0), int(x.qs[0])) + dotPacked4x8EXT(int(q1), int(x.qs[1]))
           + dotPacked4x8EXT(int(q2), int(x.qs[2])) + dotPacked4x8EXT(int(q3), int(x.qs[3]));
    int d1 = dotPacked4x8EXT(int(q4), int(x.qs[4])) + dotPacked4x8EXT(int(q5), int(x.qs[5]))
           + dotPacked4x8EXT(int(q6), int(x.qs[6])) + dotPacked4x8EXT(int(q7), int(x.qs[7]));
    int s0 = dotPacked4x8EXT(0x01010101, int(x.qs[0])) + dotPacked4x8EXT(0x01010101, int(x.qs[1]))
           + dotPacked4x8EXT(0x01010101, int(x.qs[2])) + dotPacked4x8EXT(0x01010101, int(x.qs[3]));
    int s1 = dotPacked4x8EXT(0x01010101, int(x.qs[4])) + dotPacked4x8EXT(0x01010101, int(x.qs[5]))
           + dotPacked4x8EXT(0x01010101, int(x.qs[6])) + dotPacked4x8EXT(0x01010101, int(x.qs[7]));
    return float(x.d) * ((ds0 * float(d0) + ds1 * float(d1)) - (ms0 * float(s0) + ms1 * float(s1)));
}

void dot_q2k_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    U32Buf W32 = U32Buf(w_bda);
    uint blk    = row * n_blk + (sb >> 3u);
    uint ib     = sb & 7u;
    uint n2     = ib >> 2u;
    uint nsh    = (ib & 3u) * 2u;
    uint base32 = blk * 21u;
    vec2 dd     = unpackHalf2x16(W32.d[base32 + 20u]);
    uint sc16   = (W32.d[base32 + (ib >> 1u)] >> ((ib & 1u) * 16u)) & 0xFFFFu;
    float ds0   = dd.x * float(sc16 & 0xFu);
    float ms0   = dd.y * float((sc16 >> 4u) & 0xFu);
    float ds1   = dd.x * float((sc16 >> 8u) & 0xFu);
    float ms1   = dd.y * float((sc16 >> 12u) & 0xFu);

    uint qbase = base32 + 4u + n2 * 8u;
    U32Vec4A4Buf Q4 = U32Vec4A4Buf(w_bda + uint64_t(qbase) * 4ul);
    uvec4 v0 = (Q4.d[0] >> nsh) & uvec4(0x03030303u);
    uvec4 v1 = (Q4.d[1] >> nsh) & uvec4(0x03030303u);

    a0 += dot_q2k_sub_x(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, ds0, ds1, ms0, ms1, x0);
    if (MAX_M > 1u && M > 1u) a1 += dot_q2k_sub_x(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, ds0, ds1, ms0, ms1, x1);
    if (MAX_M > 2u && M > 2u) a2 += dot_q2k_sub_x(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, ds0, ds1, ms0, ms1, x2);
    if (MAX_M > 3u && M > 3u) a3 += dot_q2k_sub_x(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, ds0, ds1, ms0, ms1, x3);
}

int dot_kbvq_sub_x(
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    BlockQ8_1 x
) {
    return dotPacked4x8EXT(int(w0), int(x.qs[0])) + dotPacked4x8EXT(int(w1), int(x.qs[1]))
         + dotPacked4x8EXT(int(w2), int(x.qs[2])) + dotPacked4x8EXT(int(w3), int(x.qs[3]))
         + dotPacked4x8EXT(int(w4), int(x.qs[4])) + dotPacked4x8EXT(int(w5), int(x.qs[5]))
         + dotPacked4x8EXT(int(w6), int(x.qs[6])) + dotPacked4x8EXT(int(w7), int(x.qs[7]));
}

void dot_kbvq_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    U32Vec2Buf W2 = U32Vec2Buf(w_bda);
    uint blk     = row * n_blk + (sb >> 3u);
    uint ib      = sb & 7u;
    uint b10     = blk * 10u;
    uvec2 hdr    = W2.d[b10];
    uint64_t h64 = uint64_t(hdr.x) | (uint64_t(hdr.y) << 32u);
    float d      = unpackHalf2x16(hdr.x).x;
    uint field   = uint((h64 >> (16u + ib * 6u)) & 0x3Ful);
    float dl     = d * float(field & 31u);
    uint cb_base = (field >> 5u) << 9u;

    uvec2 qh     = W2.d[b10 + 1u];
    uint qhb     = (((ib < 4u) ? qh.x : qh.y) >> ((ib & 3u) * 8u)) & 0xFFu;
    uvec2 q2     = W2.d[b10 + 2u + ib];
    uint w0 = s_cb[cb_base + ((q2.x & 0xFFu)          | ((qhb & 1u)   << 8u))];
    uint w1 = s_cb[cb_base + (((q2.x >> 8u)  & 0xFFu) | ((qhb & 2u)   << 7u))];
    uint w2 = s_cb[cb_base + (((q2.x >> 16u) & 0xFFu) | ((qhb & 4u)   << 6u))];
    uint w3 = s_cb[cb_base + ((q2.x >> 24u)           | ((qhb & 8u)   << 5u))];
    uint w4 = s_cb[cb_base + ((q2.y & 0xFFu)          | ((qhb & 16u)  << 4u))];
    uint w5 = s_cb[cb_base + (((q2.y >> 8u)  & 0xFFu) | ((qhb & 32u)  << 3u))];
    uint w6 = s_cb[cb_base + (((q2.y >> 16u) & 0xFFu) | ((qhb & 64u)  << 2u))];
    uint w7 = s_cb[cb_base + ((q2.y >> 24u)           | ((qhb & 128u) << 1u))];

    a0 += dl * float(x0.d) * float(dot_kbvq_sub_x(w0, w1, w2, w3, w4, w5, w6, w7, x0));
    if (MAX_M > 1u && M > 1u) a1 += dl * float(x1.d) * float(dot_kbvq_sub_x(w0, w1, w2, w3, w4, w5, w6, w7, x1));
    if (MAX_M > 2u && M > 2u) a2 += dl * float(x2.d) * float(dot_kbvq_sub_x(w0, w1, w2, w3, w4, w5, w6, w7, x2));
    if (MAX_M > 3u && M > 3u) a3 += dl * float(x3.d) * float(dot_kbvq_sub_x(w0, w1, w2, w3, w4, w5, w6, w7, x3));
}

void dot_q3s_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    BlockQ3_SBuf W = BlockQ3_SBuf(w_bda);
    uint blk  = row * n_blk + (sb >> 3u);
    uint ib   = sb & 7u;
    float dw  = float(W.b[blk].d);
    uint b_lo = uint(W.b[blk].scales[ib]);
    uint b_hi = (uint(W.b[blk].scales[8u + (ib >> 1u)]) >> ((ib & 1u) * 4u)) & 0xFu;
    float ds0 = dw * float(int((b_lo & 0xFu) | ((b_hi & 3u) << 4u)) - 32);
    float ds1 = dw * float(int((b_lo >> 4u)  | ((b_hi >> 2u) << 4u)) - 32);

    uint h32 = W.b[blk].qh[ib];
    uint q0  = W.b[blk].qs[ib * 2u];
    uint q1  = W.b[blk].qs[ib * 2u + 1u];

    uint w0 = ( q0        & 0x03030303u) | ((~(h32)       & 0x01010101u) * 0xFCu);
    uint w1 = ((q0 >> 2u) & 0x03030303u) | ((~(h32 >> 1u) & 0x01010101u) * 0xFCu);
    uint w2 = ((q0 >> 4u) & 0x03030303u) | ((~(h32 >> 2u) & 0x01010101u) * 0xFCu);
    uint w3 = ((q0 >> 6u) & 0x03030303u) | ((~(h32 >> 3u) & 0x01010101u) * 0xFCu);
    uint w4 = ( q1        & 0x03030303u) | ((~(h32 >> 4u) & 0x01010101u) * 0xFCu);
    uint w5 = ((q1 >> 2u) & 0x03030303u) | ((~(h32 >> 5u) & 0x01010101u) * 0xFCu);
    uint w6 = ((q1 >> 4u) & 0x03030303u) | ((~(h32 >> 6u) & 0x01010101u) * 0xFCu);
    uint w7 = ((q1 >> 6u) & 0x03030303u) | ((~(h32 >> 7u) & 0x01010101u) * 0xFCu);

    int c0a = dotPacked4x8EXT(int(w0), int(x0.qs[0])) + dotPacked4x8EXT(int(w1), int(x0.qs[1]))
            + dotPacked4x8EXT(int(w2), int(x0.qs[2])) + dotPacked4x8EXT(int(w3), int(x0.qs[3]));
    int c0b = dotPacked4x8EXT(int(w4), int(x0.qs[4])) + dotPacked4x8EXT(int(w5), int(x0.qs[5]))
            + dotPacked4x8EXT(int(w6), int(x0.qs[6])) + dotPacked4x8EXT(int(w7), int(x0.qs[7]));
    a0 += float(x0.d) * (ds0 * float(c0a) + ds1 * float(c0b));
    if (MAX_M > 1u && M > 1u) {
        int c1a = dotPacked4x8EXT(int(w0), int(x1.qs[0])) + dotPacked4x8EXT(int(w1), int(x1.qs[1]))
                + dotPacked4x8EXT(int(w2), int(x1.qs[2])) + dotPacked4x8EXT(int(w3), int(x1.qs[3]));
        int c1b = dotPacked4x8EXT(int(w4), int(x1.qs[4])) + dotPacked4x8EXT(int(w5), int(x1.qs[5]))
                + dotPacked4x8EXT(int(w6), int(x1.qs[6])) + dotPacked4x8EXT(int(w7), int(x1.qs[7]));
        a1 += float(x1.d) * (ds0 * float(c1a) + ds1 * float(c1b));
    }
    if (MAX_M > 2u && M > 2u) {
        int c2a = dotPacked4x8EXT(int(w0), int(x2.qs[0])) + dotPacked4x8EXT(int(w1), int(x2.qs[1]))
                + dotPacked4x8EXT(int(w2), int(x2.qs[2])) + dotPacked4x8EXT(int(w3), int(x2.qs[3]));
        int c2b = dotPacked4x8EXT(int(w4), int(x2.qs[4])) + dotPacked4x8EXT(int(w5), int(x2.qs[5]))
                + dotPacked4x8EXT(int(w6), int(x2.qs[6])) + dotPacked4x8EXT(int(w7), int(x2.qs[7]));
        a2 += float(x2.d) * (ds0 * float(c2a) + ds1 * float(c2b));
    }
    if (MAX_M > 3u && M > 3u) {
        int c3a = dotPacked4x8EXT(int(w0), int(x3.qs[0])) + dotPacked4x8EXT(int(w1), int(x3.qs[1]))
                + dotPacked4x8EXT(int(w2), int(x3.qs[2])) + dotPacked4x8EXT(int(w3), int(x3.qs[3]));
        int c3b = dotPacked4x8EXT(int(w4), int(x3.qs[4])) + dotPacked4x8EXT(int(w5), int(x3.qs[5]))
                + dotPacked4x8EXT(int(w6), int(x3.qs[6])) + dotPacked4x8EXT(int(w7), int(x3.qs[7]));
        a3 += float(x3.d) * (ds0 * float(c3a) + ds1 * float(c3b));
    }
}

void dot_gate_up_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint n_rows, bool is_iq4_soa, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    if (EXP_CLASS == 0u) {
        uint blk = row * n_blk + (sb >> 3u);
        uint ib  = sb & 7u;
        float dl;
        uint qws[4];
        if (is_iq4_soa) {
            U32Vec4Buf W4  = U32Vec4Buf(w_bda);
            U32Vec2Buf WH2 = U32Vec2Buf(w_bda + uint64_t(n_rows) * uint64_t(n_blk) * 128ul);
            uvec2 hdr = WH2.d[blk];
            float dw  = float(unpackHalf2x16(hdr.x).x);
            uint  ls  = ((hdr.y >> (4u * ib)) & 0xFu)
                      | (((hdr.x >> (16u + 2u * ib)) & 3u) << 4u);
            dl = dw * float(int(ls) - 32);
            uvec4 qv = W4.d[blk * 8u + ib];
            qws = uint[4](qv.x, qv.y, qv.z, qv.w);
        } else {
            BlockIQ4_XSBuf W  = BlockIQ4_XSBuf(w_bda);
            U32Vec2Buf     W2 = U32Vec2Buf(w_bda);
            float dw = float(W.b[blk].d);
            uint ls  = ((uint(W.b[blk].scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 0xFu)
                     | (((uint(W.b[blk].scales_h) >> (2u * ib)) & 3u) << 4u);
            dl = dw * float(int(ls) - 32);

            uint q2_idx = blk * 17u + 1u + ib * 2u;
            uvec2 p0 = W2.d[q2_idx];
            uvec2 p1 = W2.d[q2_idx + 1u];
            qws = uint[4](p0.x, p0.y, p1.x, p1.y);
        }

        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (uint u = 0u; u < 4u; ++u) {
            uint qw = qws[u];
            uint w_lo = sc_iq4_b(qw & 0xFu)
                      | (sc_iq4_b((qw >> 8u)  & 0xFu) << 8u)
                      | (sc_iq4_b((qw >> 16u) & 0xFu) << 16u)
                      | (sc_iq4_b((qw >> 24u) & 0xFu) << 24u);
            uint w_hi = sc_iq4_b((qw >> 4u)  & 0xFu)
                      | (sc_iq4_b((qw >> 12u) & 0xFu) << 8u)
                      | (sc_iq4_b((qw >> 20u) & 0xFu) << 16u)
                      | (sc_iq4_b((qw >> 28u) & 0xFu) << 24u);
            d0 += dotPacked4x8EXT(int(w_lo), int(x0.qs[u])) + dotPacked4x8EXT(int(w_hi), int(x0.qs[4u + u]));
            if (MAX_M > 1u && M > 1u)
                d1 += dotPacked4x8EXT(int(w_lo), int(x1.qs[u])) + dotPacked4x8EXT(int(w_hi), int(x1.qs[4u + u]));
            if (MAX_M > 2u && M > 2u)
                d2 += dotPacked4x8EXT(int(w_lo), int(x2.qs[u])) + dotPacked4x8EXT(int(w_hi), int(x2.qs[4u + u]));
            if (MAX_M > 3u && M > 3u)
                d3 += dotPacked4x8EXT(int(w_lo), int(x3.qs[u])) + dotPacked4x8EXT(int(w_hi), int(x3.qs[4u + u]));
        }
        a0 += dl * float(x0.d) * float(d0);
        if (MAX_M > 1u && M > 1u) a1 += dl * float(x1.d) * float(d1);
        if (MAX_M > 2u && M > 2u) a2 += dl * float(x2.d) * float(d2);
        if (MAX_M > 3u && M > 3u) a3 += dl * float(x3.d) * float(d3);
    } else if (EXP_CLASS == 1u) {
        BlockQ5_KBuf W  = BlockQ5_KBuf(w_bda);
        U32Vec4Buf   W4 = U32Vec4Buf(w_bda);
        uint blk = row * n_blk + (sb >> 3u);
        uint is  = sb & 7u;
        float dw   = float(W.b[blk].d);
        float dmin = float(W.b[blk].dmin);
        uint sc, mn;
        sc_get_scale_min_k4(is, W.b[blk].scales, sc, mn);
        float ds = dw * float(sc);
        float ms = dmin * float(mn);
        uint nsh    = (is & 1u) * 4u;
        uint h4_idx = blk * 11u + 1u;
        uint q4_idx = blk * 11u + 3u + (is & 6u);

        uvec4 r0 = ((W4.d[q4_idx]      >> nsh) & uvec4(0x0F0F0F0Fu)) | (((W4.d[h4_idx]      >> is) & uvec4(0x01010101u)) << 4u);
        uvec4 r1 = ((W4.d[q4_idx + 1u] >> nsh) & uvec4(0x0F0F0F0Fu)) | (((W4.d[h4_idx + 1u] >> is) & uvec4(0x01010101u)) << 4u);

        int d0 = dotPacked4x8EXT(int(r0.x), int(x0.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x0.qs[1]))
               + dotPacked4x8EXT(int(r0.z), int(x0.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x0.qs[3]))
               + dotPacked4x8EXT(int(r1.x), int(x0.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x0.qs[5]))
               + dotPacked4x8EXT(int(r1.z), int(x0.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x0.qs[7]));
        a0 += ds * float(x0.d) * float(d0) - ms * float(x0.s);
        if (MAX_M > 1u && M > 1u) {
            int d1 = dotPacked4x8EXT(int(r0.x), int(x1.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x1.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x1.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x1.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x1.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x1.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x1.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x1.qs[7]));
            a1 += ds * float(x1.d) * float(d1) - ms * float(x1.s);
        }
        if (MAX_M > 2u && M > 2u) {
            int d2 = dotPacked4x8EXT(int(r0.x), int(x2.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x2.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x2.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x2.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x2.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x2.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x2.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x2.qs[7]));
            a2 += ds * float(x2.d) * float(d2) - ms * float(x2.s);
        }
        if (MAX_M > 3u && M > 3u) {
            int d3 = dotPacked4x8EXT(int(r0.x), int(x3.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x3.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x3.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x3.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x3.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x3.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x3.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x3.qs[7]));
            a3 += ds * float(x3.d) * float(d3) - ms * float(x3.s);
        }
    } else if (EXP_CLASS == 3u) {
        dot_q4k_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    } else if (EXP_CLASS == 4u) {
        dot_q2k_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    } else if (EXP_CLASS == 5u) {
        dot_kbvq_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    } else if (EXP_CLASS == 6u) {
        dot_q3s_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    } else {
        uint nb32 = n_blk << 3u;
        BlockQ8_0 w = BlockQ8_0Buf(w_bda).b[row * nb32 + sb];
        float dw = float(w.d);
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (uint u = 0u; u < 8u; ++u) {
            uint wq = uint(w.qs[2u * u]) | (uint(w.qs[2u * u + 1u]) << 16u);
            d0 += dotPacked4x8EXT(int(wq), int(x0.qs[u]));
            if (MAX_M > 1u && M > 1u) d1 += dotPacked4x8EXT(int(wq), int(x1.qs[u]));
            if (MAX_M > 2u && M > 2u) d2 += dotPacked4x8EXT(int(wq), int(x2.qs[u]));
            if (MAX_M > 3u && M > 3u) d3 += dotPacked4x8EXT(int(wq), int(x3.qs[u]));
        }
        a0 += dw * float(x0.d) * float(d0);
        if (MAX_M > 1u && M > 1u) a1 += dw * float(x1.d) * float(d1);
        if (MAX_M > 2u && M > 2u) a2 += dw * float(x2.d) * float(d2);
        if (MAX_M > 3u && M > 3u) a3 += dw * float(x3.d) * float(d3);
    }
}

void dot_down_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    if (EXP_CLASS == 0u || EXP_CLASS == 3u) {
        dot_q4k_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    } else {
        dot_gate_up_m4(w_bda, row, sb, n_blk, 0u, false, M, x0, x1, x2, x3, a0, a1, a2, a3);
    }
}

void main() {
    uint lane   = gl_SubgroupInvocationID;
    uint sg_id  = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    uint sg_sz  = gl_SubgroupSize;

    if (EXP_CLASS == 5u) {
        uint64_t cb_bda = (pc.accum == 2u) ? pc.up_bda : ((STAGE == 0u) ? pc.down_bda : pc.gate_bda);
        U32Buf CB = U32Buf(cb_bda);
        for (uint i = gl_LocalInvocationID.x; i < 1024u; i += 64u) {
            s_cb[i] = CB.d[i];
        }
        barrier();
    }

    uint64_t gate_bda, up_bda, down_bda, x_q8_bda, out_bda;
    uint M, accum, tpack;
    float rw0, rw1, rw2, rw3;

    if (pc.accum == 2u) {
        ExpDesc ed = ExpDescBuf(pc.gate_bda).d[gl_WorkGroupID.y];
        gate_bda = ed.gate_bda;
        up_bda   = ed.up_bda;
        down_bda = ed.down_bda;
        x_q8_bda = (STAGE == 1u) ? ed.inter_q8_bda : ed.x_q8_bda;
        out_bda  = (STAGE == 0u) ? ed.inter_bda    : ed.out_bda;
        M        = ed.M;
        tpack    = ed.pad;
        accum    = 0u;
        rw0 = ed.rw0; rw1 = ed.rw1; rw2 = ed.rw2; rw3 = ed.rw3;
    } else {
        gate_bda = pc.gate_bda;
        up_bda   = pc.up_bda;
        down_bda = pc.down_bda;
        x_q8_bda = pc.x_q8_bda;
        out_bda  = pc.out_bda;
        M        = pc.M;
        tpack    = 0u;
        accum    = pc.accum;
        rw0 = pc.rw0; rw1 = pc.rw1; rw2 = pc.rw2; rw3 = pc.rw3;
    }

    if (STAGE == 0u) {
        uint row = gl_WorkGroupID.x * num_sg + sg_id;
        if (row >= pc.ff_dim) return;

        BlockQ8_1Buf X = BlockQ8_1Buf(x_q8_bda);
        F32Buf       O = F32Buf(out_bda);
        uint n_sb  = pc.hidden >> 5u;
        uint n_blk = pc.hidden >> 8u;

        uint t0 = 0u, t1 = 1u, t2 = 2u, t3 = 3u;
        if (tpack != 0u) {
            t0 = (tpack & 0xFFu) - 1u;
            t1 = ((tpack >> 8u)  & 0xFFu) - 1u;
            t2 = ((tpack >> 16u) & 0xFFu) - 1u;
            t3 = ((tpack >> 24u) & 0xFFu) - 1u;
        }

        bool     is_iq4_soa = (EXP_CLASS == 0u) && ((gate_bda & 1ul) != 0ul);
        uint64_t g_addr     = (EXP_CLASS == 0u) ? (gate_bda & ~1ul) : gate_bda;
        float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        for (uint sb = lane; sb < n_sb; sb += sg_sz) {
            BlockQ8_1 x0 = X.b[t0 * n_sb + sb];
            BlockQ8_1 x1, x2, x3;
            if (MAX_M > 1u && M > 1u) x1 = X.b[t1 * n_sb + sb];
            if (MAX_M > 2u && M > 2u) x2 = X.b[t2 * n_sb + sb];
            if (MAX_M > 3u && M > 3u) x3 = X.b[t3 * n_sb + sb];
            dot_gate_up_m4(g_addr, row, sb, n_blk, pc.ff_dim, is_iq4_soa, M, x0, x1, x2, x3, g0, g1, g2, g3);
            dot_gate_up_m4(up_bda, row, sb, n_blk, pc.ff_dim, is_iq4_soa, M, x0, x1, x2, x3, u0, u1, u2, u3);
        }
        g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
        if (MAX_M > 1u && M > 1u) { g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
        if (MAX_M > 2u && M > 2u) { g2 = subgroupAdd(g2); u2 = subgroupAdd(u2); }
        if (MAX_M > 3u && M > 3u) { g3 = subgroupAdd(g3); u3 = subgroupAdd(u3); }

        if (subgroupElect()) {
            O.d[row] = sc_silu(g0) * u0;
            if (MAX_M > 1u && M > 1u) O.d[pc.ff_dim + row]      = sc_silu(g1) * u1;
            if (MAX_M > 2u && M > 2u) O.d[2u * pc.ff_dim + row] = sc_silu(g2) * u2;
            if (MAX_M > 3u && M > 3u) O.d[3u * pc.ff_dim + row] = sc_silu(g3) * u3;
        }
        return;
    }

    /* STAGE == 1u */
    BlockQ8_1Buf X = BlockQ8_1Buf(x_q8_bda);
    F32Buf       O = F32Buf(out_bda);
    uint n_sb  = pc.ff_dim >> 5u;
    uint n_blk = pc.ff_dim >> 8u;

    /* Pair-based Q4_K / Q5_K fast path: 8 lanes/row (4 rows/subgroup, 8 rows/WG), 0 duplicate loads! */
    if ((EXP_CLASS == 0u || EXP_CLASS == 1u || EXP_CLASS == 3u) && n_sb == 16u && sg_sz == 32u) {
        uint row_in_sg = lane >> 3u; /* 0..3 */
        uint pair      = lane & 7u;  /* 0..7 */
        uint row       = gl_WorkGroupID.x * (num_sg * 4u) + sg_id * 4u + row_in_sg;
        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        if (row < pc.hidden) {
            dot_q4k_q5k_pair_m4(down_bda, row, pair, n_blk, n_sb, M, X, d0, d1, d2, d3);
        }
        d0 += subgroupShuffleXor(d0, 4u);
        d0 += subgroupShuffleXor(d0, 2u);
        d0 += subgroupShuffleXor(d0, 1u);
        if (MAX_M > 1u && M > 1u) {
            d1 += subgroupShuffleXor(d1, 4u);
            d1 += subgroupShuffleXor(d1, 2u);
            d1 += subgroupShuffleXor(d1, 1u);
        }
        if (MAX_M > 2u && M > 2u) {
            d2 += subgroupShuffleXor(d2, 4u);
            d2 += subgroupShuffleXor(d2, 2u);
            d2 += subgroupShuffleXor(d2, 1u);
        }
        if (MAX_M > 3u && M > 3u) {
            d3 += subgroupShuffleXor(d3, 4u);
            d3 += subgroupShuffleXor(d3, 2u);
            d3 += subgroupShuffleXor(d3, 1u);
        }
        if (pair == 0u && row < pc.hidden) {
            if (accum != 0u) {
                O.d[row] += d0 * rw0;
                if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      += d1 * rw1;
                if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] += d2 * rw2;
                if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] += d3 * rw3;
            } else {
                O.d[row] = d0 * rw0;
                if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      = d1 * rw1;
                if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] = d2 * rw2;
                if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] = d3 * rw3;
            }
        }
        return;
    }

    if (n_sb <= 16u && sg_sz == 32u) {
        uint half_id = lane >> 4u;
        uint sb      = lane & 15u;
        uint row     = gl_WorkGroupID.x * (num_sg * 2u) + sg_id * 2u + half_id;

        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        if (row < pc.hidden && sb < n_sb) {
            BlockQ8_1 x0 = X.b[sb];
            BlockQ8_1 x1, x2, x3;
            if (MAX_M > 1u && M > 1u) x1 = X.b[n_sb + sb];
            if (MAX_M > 2u && M > 2u) x2 = X.b[2u * n_sb + sb];
            if (MAX_M > 3u && M > 3u) x3 = X.b[3u * n_sb + sb];
            dot_down_m4(down_bda, row, sb, n_blk, M, x0, x1, x2, x3, d0, d1, d2, d3);
        }

        d0 += subgroupShuffleXor(d0, 8u);
        d0 += subgroupShuffleXor(d0, 4u);
        d0 += subgroupShuffleXor(d0, 2u);
        d0 += subgroupShuffleXor(d0, 1u);
        if (MAX_M > 1u && M > 1u) {
            d1 += subgroupShuffleXor(d1, 8u);
            d1 += subgroupShuffleXor(d1, 4u);
            d1 += subgroupShuffleXor(d1, 2u);
            d1 += subgroupShuffleXor(d1, 1u);
        }
        if (MAX_M > 2u && M > 2u) {
            d2 += subgroupShuffleXor(d2, 8u);
            d2 += subgroupShuffleXor(d2, 4u);
            d2 += subgroupShuffleXor(d2, 2u);
            d2 += subgroupShuffleXor(d2, 1u);
        }
        if (MAX_M > 3u && M > 3u) {
            d3 += subgroupShuffleXor(d3, 8u);
            d3 += subgroupShuffleXor(d3, 4u);
            d3 += subgroupShuffleXor(d3, 2u);
            d3 += subgroupShuffleXor(d3, 1u);
        }

        if (sb == 0u && row < pc.hidden) {
            if (accum != 0u) {
                O.d[row] += d0 * rw0;
                if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      += d1 * rw1;
                if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] += d2 * rw2;
                if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] += d3 * rw3;
            } else {
                O.d[row] = d0 * rw0;
                if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      = d1 * rw1;
                if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] = d2 * rw2;
                if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] = d3 * rw3;
            }
        }
        return;
    }

    uint row = gl_WorkGroupID.x * num_sg + sg_id;
    if (row >= pc.hidden) return;

    float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
    for (uint sb = lane; sb < n_sb; sb += sg_sz) {
        BlockQ8_1 x0 = X.b[sb];
        BlockQ8_1 x1, x2, x3;
        if (MAX_M > 1u && M > 1u) x1 = X.b[n_sb + sb];
        if (MAX_M > 2u && M > 2u) x2 = X.b[2u * n_sb + sb];
        if (MAX_M > 3u && M > 3u) x3 = X.b[3u * n_sb + sb];
        dot_down_m4(down_bda, row, sb, n_blk, M, x0, x1, x2, x3, d0, d1, d2, d3);
    }
    d0 = subgroupAdd(d0);
    if (MAX_M > 1u && M > 1u) d1 = subgroupAdd(d1);
    if (MAX_M > 2u && M > 2u) d2 = subgroupAdd(d2);
    if (MAX_M > 3u && M > 3u) d3 = subgroupAdd(d3);

    if (subgroupElect()) {
        if (accum != 0u) {
            O.d[row] += d0 * rw0;
            if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      += d1 * rw1;
            if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] += d2 * rw2;
            if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] += d3 * rw3;
        } else {
            O.d[row] = d0 * rw0;
            if (MAX_M > 1u && M > 1u) O.d[pc.hidden + row]      = d1 * rw1;
            if (MAX_M > 2u && M > 2u) O.d[2u * pc.hidden + row] = d2 * rw2;
            if (MAX_M > 3u && M > 3u) O.d[3u * pc.hidden + row] = d3 * rw3;
        }
    }
}
