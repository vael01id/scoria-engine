#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* LDS-Tiled M = 5..16 Hot Prefill MoE SwiGLU Shader (P7-8, 256 threads/WG).
 * Loads each expert's weight subblock ONCE across up to 16 tokens while cooperatively caching
 * M x 32 BlockQ8_1 activation tiles in bank-conflict-free LDS (stride 9 uints, 18.0 KiB),
 * eliminating 8x..16x global X loads and inside-loop token unpacking.
 *
 *   EXP_CLASS = 0: Class A (L3..32)         gate=IQ4_XS, up=IQ4_XS, down=Q4_K
 *   EXP_CLASS = 1: Class B (L0..2, L33..39) gate=Q5_K,   up=Q5_K,   down=Q5_K
 *   EXP_CLASS = 2: Class C (L40)            gate=Q8_0,   up=Q8_0,   down=Q8_0
 *   EXP_CLASS = 3: Class C-Q4K              gate=Q4_K,   up=Q4_K,   down=Q4_K
 *   EXP_CLASS = 4: HOBBIT Q2_K shadow       gate=Q2_K,   up=Q2_K,   down=Q2_K
 *   EXP_CLASS = 5: KBVQ-MoE 2.25-bpw VQ     gate=KBVQ,   up=KBVQ,   down=KBVQ
 *   EXP_CLASS = 6: Q3_S 3.50-bpw shadow     gate=Q3_S,   up=Q3_S,   down=Q3_S
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint EXP_CLASS = 0u;
layout(constant_id = 1) const uint STAGE     = 0u;

shared uint s_cb[1024];
shared uint s_x[16 * 32 * 9]; /* 18.0 KiB LDS: 16 tokens x 32 subblocks x 9 uints (stride 9 = 0 bank conflicts) */

struct PfGemmDesc {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint     M;           /* 5..16 */
    uint     tok_pack[4]; /* 16 x uint8_t token indices */
    float    rw[16];
    uint     pad;
}; /* 144 bytes */

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PfGemmDescBuf {
    PfGemmDesc d[];
};

layout(push_constant) uniform Push {
    uint64_t desc_bda;
    uint64_t cb_bda;
    uint     hidden;
    uint     ff_dim;
} pc;

uint unpack_tok(uint tp0, uint tp1, uint tp2, uint tp3, uint m) {
    uint w = (m < 8u) ? ((m < 4u) ? tp0 : tp1) : ((m < 12u) ? tp2 : tp3);
    return (w >> ((m & 3u) << 3u)) & 0xFFu;
}

void load_x_tile_packed(U32Buf X32, uint n_sb, uint sb0, uint sb_cnt, uint M, uint tp0, uint tp1, uint tp2, uint tp3) {
    uint n_tot = M * sb_cnt;
    for (uint idx = gl_LocalInvocationID.x; idx < n_tot; idx += 256u) {
        uint m    = idx / sb_cnt;
        uint l_sb = idx - m * sb_cnt;
        uint tm   = unpack_tok(tp0, tp1, tp2, tp3, m);
        uint src  = (tm * n_sb + sb0 + l_sb) * 9u;
        uint dst  = (m * 32u + l_sb) * 9u;
        for (uint k = 0u; k < 9u; ++k) s_x[dst + k] = X32.d[src + k];
    }
    barrier();
}

void load_x_tile_seq(U32Buf X32, uint n_sb, uint sb0, uint sb_cnt, uint M) {
    uint n_tot = M * sb_cnt;
    for (uint idx = gl_LocalInvocationID.x; idx < n_tot; idx += 256u) {
        uint m    = idx / sb_cnt;
        uint l_sb = idx - m * sb_cnt;
        uint src  = (m * n_sb + sb0 + l_sb) * 9u;
        uint dst  = (m * 32u + l_sb) * 9u;
        for (uint k = 0u; k < 9u; ++k) s_x[dst + k] = X32.d[src + k];
    }
    barrier();
}

void dot_q4k_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint M,
    inout float acc[16]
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

    for (uint m = 0u; m < M; ++m) {
        uint xb   = (m * 32u + l_sb) * 9u;
        vec2 ds_x = unpackHalf2x16(s_x[xb]);
        int dm = dotPacked4x8EXT(int(r0.x), int(s_x[xb + 1u])) + dotPacked4x8EXT(int(r0.y), int(s_x[xb + 2u]))
               + dotPacked4x8EXT(int(r0.z), int(s_x[xb + 3u])) + dotPacked4x8EXT(int(r0.w), int(s_x[xb + 4u]))
               + dotPacked4x8EXT(int(r1.x), int(s_x[xb + 5u])) + dotPacked4x8EXT(int(r1.y), int(s_x[xb + 6u]))
               + dotPacked4x8EXT(int(r1.z), int(s_x[xb + 7u])) + dotPacked4x8EXT(int(r1.w), int(s_x[xb + 8u]));
        acc[m] += ds * ds_x.x * float(dm) - ms * ds_x.y;
    }
}

void dot_q2k_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint M,
    inout float acc[16]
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
    uint q0 = (W32.d[qbase + 0u] >> nsh) & 0x03030303u;
    uint q1 = (W32.d[qbase + 1u] >> nsh) & 0x03030303u;
    uint q2 = (W32.d[qbase + 2u] >> nsh) & 0x03030303u;
    uint q3 = (W32.d[qbase + 3u] >> nsh) & 0x03030303u;
    uint q4 = (W32.d[qbase + 4u] >> nsh) & 0x03030303u;
    uint q5 = (W32.d[qbase + 5u] >> nsh) & 0x03030303u;
    uint q6 = (W32.d[qbase + 6u] >> nsh) & 0x03030303u;
    uint q7 = (W32.d[qbase + 7u] >> nsh) & 0x03030303u;

    for (uint m = 0u; m < M; ++m) {
        uint xb   = (m * 32u + l_sb) * 9u;
        float xd  = unpackHalf2x16(s_x[xb]).x;
        uint xm0 = s_x[xb + 1u], xm1 = s_x[xb + 2u], xm2 = s_x[xb + 3u], xm3 = s_x[xb + 4u];
        uint xm4 = s_x[xb + 5u], xm5 = s_x[xb + 6u], xm6 = s_x[xb + 7u], xm7 = s_x[xb + 8u];
        int d0 = dotPacked4x8EXT(int(q0), int(xm0)) + dotPacked4x8EXT(int(q1), int(xm1))
               + dotPacked4x8EXT(int(q2), int(xm2)) + dotPacked4x8EXT(int(q3), int(xm3));
        int d1 = dotPacked4x8EXT(int(q4), int(xm4)) + dotPacked4x8EXT(int(q5), int(xm5))
               + dotPacked4x8EXT(int(q6), int(xm6)) + dotPacked4x8EXT(int(q7), int(xm7));
        int s0 = dotPacked4x8EXT(0x01010101, int(xm0)) + dotPacked4x8EXT(0x01010101, int(xm1))
               + dotPacked4x8EXT(0x01010101, int(xm2)) + dotPacked4x8EXT(0x01010101, int(xm3));
        int s1 = dotPacked4x8EXT(0x01010101, int(xm4)) + dotPacked4x8EXT(0x01010101, int(xm5))
               + dotPacked4x8EXT(0x01010101, int(xm6)) + dotPacked4x8EXT(0x01010101, int(xm7));
        acc[m] += xd * ((ds0 * float(d0) + ds1 * float(d1)) - (ms0 * float(s0) + ms1 * float(s1)));
    }
}

void dot_kbvq_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint M,
    inout float acc[16]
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

    for (uint m = 0u; m < M; ++m) {
        uint xb  = (m * 32u + l_sb) * 9u;
        float xd = unpackHalf2x16(s_x[xb]).x;
        int dm = dotPacked4x8EXT(int(w0), int(s_x[xb + 1u])) + dotPacked4x8EXT(int(w1), int(s_x[xb + 2u]))
               + dotPacked4x8EXT(int(w2), int(s_x[xb + 3u])) + dotPacked4x8EXT(int(w3), int(s_x[xb + 4u]))
               + dotPacked4x8EXT(int(w4), int(s_x[xb + 5u])) + dotPacked4x8EXT(int(w5), int(s_x[xb + 6u]))
               + dotPacked4x8EXT(int(w6), int(s_x[xb + 7u])) + dotPacked4x8EXT(int(w7), int(s_x[xb + 8u]));
        acc[m] += dl * xd * float(dm);
    }
}

void dot_q3s_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint M,
    inout float acc[16]
) {
    U32Buf W32 = U32Buf(w_bda);
    uint blk  = row * n_blk + (sb >> 3u);
    uint ib   = sb & 7u;
    uint b0   = blk * 28u;
    float dw  = unpackHalf2x16(W32.d[b0]).x;
    uint sc_l = W32.d[b0 + 1u + (ib >> 2u)];
    uint b_lo = (sc_l >> ((ib & 3u) * 8u)) & 0xFFu;
    uint b_hi = (W32.d[b0 + 3u] >> (ib * 4u)) & 0xFu;
    float ds0 = dw * float(int((b_lo & 0xFu) | ((b_hi & 3u) << 4u)) - 32);
    float ds1 = dw * float(int((b_lo >> 4u)  | ((b_hi >> 2u) << 4u)) - 32);

    uint h32 = W32.d[b0 + 4u + ib];
    uint q0  = W32.d[b0 + 12u + ib * 2u];
    uint q1  = W32.d[b0 + 13u + ib * 2u];

    uint w0 = ( q0        & 0x03030303u) | ((~(h32)       & 0x01010101u) * 0xFCu);
    uint w1 = ((q0 >> 2u) & 0x03030303u) | ((~(h32 >> 1u) & 0x01010101u) * 0xFCu);
    uint w2 = ((q0 >> 4u) & 0x03030303u) | ((~(h32 >> 2u) & 0x01010101u) * 0xFCu);
    uint w3 = ((q0 >> 6u) & 0x03030303u) | ((~(h32 >> 3u) & 0x01010101u) * 0xFCu);
    uint w4 = ( q1        & 0x03030303u) | ((~(h32 >> 4u) & 0x01010101u) * 0xFCu);
    uint w5 = ((q1 >> 2u) & 0x03030303u) | ((~(h32 >> 5u) & 0x01010101u) * 0xFCu);
    uint w6 = ((q1 >> 4u) & 0x03030303u) | ((~(h32 >> 6u) & 0x01010101u) * 0xFCu);
    uint w7 = ((q1 >> 6u) & 0x03030303u) | ((~(h32 >> 7u) & 0x01010101u) * 0xFCu);

    for (uint m = 0u; m < M; ++m) {
        uint xb  = (m * 32u + l_sb) * 9u;
        float xd = unpackHalf2x16(s_x[xb]).x;
        int ca = dotPacked4x8EXT(int(w0), int(s_x[xb + 1u])) + dotPacked4x8EXT(int(w1), int(s_x[xb + 2u]))
               + dotPacked4x8EXT(int(w2), int(s_x[xb + 3u])) + dotPacked4x8EXT(int(w3), int(s_x[xb + 4u]));
        int cb = dotPacked4x8EXT(int(w4), int(s_x[xb + 5u])) + dotPacked4x8EXT(int(w5), int(s_x[xb + 6u]))
               + dotPacked4x8EXT(int(w6), int(s_x[xb + 7u])) + dotPacked4x8EXT(int(w7), int(s_x[xb + 8u]));
        acc[m] += xd * (ds0 * float(ca) + ds1 * float(cb));
    }
}

void dot_gate_up_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint n_rows, bool is_iq4_soa, uint M,
    inout float acc[16]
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
        uint w_lo[4], w_hi[4];
        for (uint u = 0u; u < 4u; ++u) {
            uint qw = qws[u];
            w_lo[u] = sc_iq4_b(qw & 0xFu)
                    | (sc_iq4_b((qw >> 8u)  & 0xFu) << 8u)
                    | (sc_iq4_b((qw >> 16u) & 0xFu) << 16u)
                    | (sc_iq4_b((qw >> 24u) & 0xFu) << 24u);
            w_hi[u] = sc_iq4_b((qw >> 4u)  & 0xFu)
                    | (sc_iq4_b((qw >> 12u) & 0xFu) << 8u)
                    | (sc_iq4_b((qw >> 20u) & 0xFu) << 16u)
                    | (sc_iq4_b((qw >> 28u) & 0xFu) << 24u);
        }
        for (uint m = 0u; m < M; ++m) {
            uint xb  = (m * 32u + l_sb) * 9u;
            float xd = unpackHalf2x16(s_x[xb]).x;
            int dm = 0;
            for (uint u = 0u; u < 4u; ++u) {
                dm += dotPacked4x8EXT(int(w_lo[u]), int(s_x[xb + 1u + u]))
                    + dotPacked4x8EXT(int(w_hi[u]), int(s_x[xb + 5u + u]));
            }
            acc[m] += dl * xd * float(dm);
        }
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

        for (uint m = 0u; m < M; ++m) {
            uint xb   = (m * 32u + l_sb) * 9u;
            vec2 ds_x = unpackHalf2x16(s_x[xb]);
            int dm = dotPacked4x8EXT(int(r0.x), int(s_x[xb + 1u])) + dotPacked4x8EXT(int(r0.y), int(s_x[xb + 2u]))
                   + dotPacked4x8EXT(int(r0.z), int(s_x[xb + 3u])) + dotPacked4x8EXT(int(r0.w), int(s_x[xb + 4u]))
                   + dotPacked4x8EXT(int(r1.x), int(s_x[xb + 5u])) + dotPacked4x8EXT(int(r1.y), int(s_x[xb + 6u]))
                   + dotPacked4x8EXT(int(r1.z), int(s_x[xb + 7u])) + dotPacked4x8EXT(int(r1.w), int(s_x[xb + 8u]));
            acc[m] += ds * ds_x.x * float(dm) - ms * ds_x.y;
        }
    } else if (EXP_CLASS == 3u) {
        dot_q4k_m16(w_bda, row, sb, l_sb, n_blk, M, acc);
    } else if (EXP_CLASS == 4u) {
        dot_q2k_m16(w_bda, row, sb, l_sb, n_blk, M, acc);
    } else if (EXP_CLASS == 5u) {
        dot_kbvq_m16(w_bda, row, sb, l_sb, n_blk, M, acc);
    } else if (EXP_CLASS == 6u) {
        dot_q3s_m16(w_bda, row, sb, l_sb, n_blk, M, acc);
    } else {
        uint nb32 = n_blk << 3u;
        BlockQ8_0 w = BlockQ8_0Buf(w_bda).b[row * nb32 + sb];
        float dw = float(w.d);
        uint wq[8];
        for (uint u = 0u; u < 8u; ++u) {
            wq[u] = uint(w.qs[2u * u]) | (uint(w.qs[2u * u + 1u]) << 16u);
        }
        for (uint m = 0u; m < M; ++m) {
            uint xb  = (m * 32u + l_sb) * 9u;
            float xd = unpackHalf2x16(s_x[xb]).x;
            int dm = 0;
            for (uint u = 0u; u < 8u; ++u) dm += dotPacked4x8EXT(int(wq[u]), int(s_x[xb + 1u + u]));
            acc[m] += dw * xd * float(dm);
        }
    }
}

void dot_down_m16(
    uint64_t w_bda, uint row, uint sb, uint l_sb, uint n_blk, uint M,
    inout float acc[16]
) {
    if (EXP_CLASS == 0u || EXP_CLASS == 3u) {
        dot_q4k_m16(w_bda, row, sb, l_sb, n_blk, M, acc);
    } else {
        dot_gate_up_m16(w_bda, row, sb, l_sb, n_blk, 0u, false, M, acc);
    }
}

void main() {
    uint lane   = gl_SubgroupInvocationID;
    uint sg_id  = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    uint sg_sz  = gl_SubgroupSize;

    if (EXP_CLASS == 5u) {
        U32Buf CB = U32Buf(pc.cb_bda);
        for (uint i = gl_LocalInvocationID.x; i < 1024u; i += 256u) {
            s_cb[i] = CB.d[i];
        }
        barrier();
    }

    PfGemmDesc ed = PfGemmDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
    uint M = min(ed.M, 16u);

    if (STAGE == 0u) {
        uint row     = gl_WorkGroupID.x * num_sg + sg_id;
        bool has_row = row < pc.ff_dim;

        U32Buf X32 = U32Buf(ed.x_q8_bda);
        F32Buf O   = F32Buf(ed.inter_bda);
        uint n_sb  = pc.hidden >> 5u;
        uint n_blk = pc.hidden >> 8u;
        uint tp0 = ed.tok_pack[0], tp1 = ed.tok_pack[1], tp2 = ed.tok_pack[2], tp3 = ed.tok_pack[3];

        float g[16], u[16];
        for (uint m = 0u; m < 16u; ++m) { g[m] = 0.0; u[m] = 0.0; }

        bool     is_iq4_soa = (EXP_CLASS == 0u) && ((ed.gate_bda & 1ul) != 0ul);
        uint64_t g_addr     = (EXP_CLASS == 0u) ? (ed.gate_bda & ~1ul) : ed.gate_bda;
        for (uint sb0 = 0u; sb0 < n_sb; sb0 += 32u) {
            uint sb_cnt = min(32u, n_sb - sb0);
            load_x_tile_packed(X32, n_sb, sb0, sb_cnt, M, tp0, tp1, tp2, tp3);
            if (has_row && lane < sb_cnt) {
                uint sb = sb0 + lane;
                dot_gate_up_m16(g_addr,    row, sb, lane, n_blk, pc.ff_dim, is_iq4_soa, M, g);
                dot_gate_up_m16(ed.up_bda, row, sb, lane, n_blk, pc.ff_dim, is_iq4_soa, M, u);
            }
            if (sb0 + 32u < n_sb) barrier();
        }
        if (!has_row) return;
        for (uint m = 0u; m < M; ++m) {
            g[m] = subgroupAdd(g[m]);
            u[m] = subgroupAdd(u[m]);
        }
        if (subgroupElect()) {
            for (uint m = 0u; m < M; ++m) {
                O.d[m * pc.ff_dim + row] = sc_silu(g[m]) * u[m];
            }
        }
        return;
    }

    /* STAGE == 1u */
    U32Buf X32 = U32Buf(ed.inter_q8_bda);
    F32Buf O   = F32Buf(ed.out_bda);
    uint n_sb  = pc.ff_dim >> 5u;
    uint n_blk = pc.ff_dim >> 8u;

    if (n_sb <= 16u && sg_sz == 32u) {
        load_x_tile_seq(X32, n_sb, 0u, n_sb, M);

        uint half_id = lane >> 4u;
        uint sb      = lane & 15u;
        uint row     = gl_WorkGroupID.x * (num_sg * 2u) + sg_id * 2u + half_id;

        float d[16];
        for (uint m = 0u; m < 16u; ++m) d[m] = 0.0;

        if (row < pc.hidden && sb < n_sb) {
            dot_down_m16(ed.down_bda, row, sb, sb, n_blk, M, d);
        }
        for (uint m = 0u; m < M; ++m) {
            d[m] += subgroupShuffleXor(d[m], 8u);
            d[m] += subgroupShuffleXor(d[m], 4u);
            d[m] += subgroupShuffleXor(d[m], 2u);
            d[m] += subgroupShuffleXor(d[m], 1u);
        }
        if (sb == 0u && row < pc.hidden) {
            for (uint m = 0u; m < M; ++m) {
                O.d[m * pc.hidden + row] = d[m] * ed.rw[m];
            }
        }
        return;
    }

    uint row     = gl_WorkGroupID.x * num_sg + sg_id;
    bool has_row = row < pc.hidden;

    float d[16];
    for (uint m = 0u; m < 16u; ++m) d[m] = 0.0;
    for (uint sb0 = 0u; sb0 < n_sb; sb0 += 32u) {
        uint sb_cnt = min(32u, n_sb - sb0);
        load_x_tile_seq(X32, n_sb, sb0, sb_cnt, M);
        if (has_row && lane < sb_cnt) {
            dot_down_m16(ed.down_bda, row, sb0 + lane, lane, n_blk, M, d);
        }
        if (sb0 + 32u < n_sb) barrier();
    }
    if (!has_row) return;
    for (uint m = 0u; m < M; ++m) d[m] = subgroupAdd(d[m]);
    if (subgroupElect()) {
        for (uint m = 0u; m < M; ++m) {
            O.d[m * pc.hidden + row] = d[m] * ed.rw[m];
        }
    }
}
