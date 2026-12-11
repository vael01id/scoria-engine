#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Routed expert SwiGLU shader supporting all AD-IQ4_XS + Q4_K MTP expert classes, M = 1..4,
 * load-once weight amortization across M, 2-rows/Wave32 Stage 1 (100% lane util for ff_dim=512),
 * and multi-expert batched dispatch (pc.accum == 2u: pc.gate_bda = ExpDescBuf, gy = n_batch).
 *
 *   EXP_CLASS = 0: Class A (L3..32)        gate=IQ4_XS, up=IQ4_XS, down=Q4_K
 *   EXP_CLASS = 1: Class B (L0..2, L33..39) gate=Q5_K,  up=Q5_K,   down=Q5_K
 *   EXP_CLASS = 2: Class C (L40 MTP)        gate=Q8_0,  up=Q8_0,   down=Q8_0
 *   EXP_CLASS = 3: Class C-Q4K (L40 MTP)    gate=Q4_K,  up=Q4_K,   down=Q4_K
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint EXP_CLASS = 0u;
layout(constant_id = 1) const uint STAGE     = 2u;
layout(constant_id = 2) const uint MAX_M     = 4u;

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
    uint64_t gate_bda;   /* W_gate [ff_dim, hidden], or ExpDescBuf when accum == 2u */
    uint64_t up_bda;     /* W_up   [ff_dim, hidden] */
    uint64_t down_bda;   /* W_down [hidden, ff_dim] */
    uint64_t x_q8_bda;   /* Stage 0/2: X_q8_1 [M, hidden/32]; Stage 1: inter_q8_1 [M, ff_dim/32] */
    uint64_t out_bda;    /* Stage 0: F32 inter[M, ff_dim]; Stage 1/2: F32 out[M, hidden] */
    uint     hidden;     /* 2048 */
    uint     ff_dim;     /* 512 */
    uint     M;          /* 1..4 */
    uint     accum;      /* 0 = overwrite, 1 = add, 2 = batched via ExpDescBuf(gate_bda)[gy] */
    float    rw0;
    float    rw1;
    float    rw2;
    float    rw3;
} pc;

/* LDS for STAGE == 2 & IQ4NL LUT (EXP_CLASS == 0) */
shared float     s_h[4][512];
shared BlockQ8_1 s_hq[4][16];
shared int       s_iq4[16];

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

void dot_gate_up_m4(
    uint64_t w_bda, uint row, uint sb, uint n_blk, uint M,
    BlockQ8_1 x0, BlockQ8_1 x1, BlockQ8_1 x2, BlockQ8_1 x3,
    inout float a0, inout float a1, inout float a2, inout float a3
) {
    if (EXP_CLASS == 0u) {
        BlockIQ4_XSBuf W  = BlockIQ4_XSBuf(w_bda);
        U32Vec2Buf     W2 = U32Vec2Buf(w_bda);
        uint blk = row * n_blk + (sb >> 3u);
        uint ib  = sb & 7u;
        float dw = float(W.b[blk].d);
        uint ls  = ((uint(W.b[blk].scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 0xFu)
                 | (((uint(W.b[blk].scales_h) >> (2u * ib)) & 3u) << 4u);
        float dl = dw * float(int(ls) - 32);

        uint q2_idx = blk * 17u + 1u + ib * 2u;
        uvec2 p0 = W2.d[q2_idx];
        uvec2 p1 = W2.d[q2_idx + 1u];
        uint qws[4] = uint[4](p0.x, p0.y, p1.x, p1.y);
        uint w_lo[4], w_hi[4];
        for (uint u = 0u; u < 4u; ++u) {
            uint qw = qws[u];
            w_lo[u] = sc_pack_i8x4(
                s_iq4[(qw)        & 0xFu],
                s_iq4[(qw >> 8u)  & 0xFu],
                s_iq4[(qw >> 16u) & 0xFu],
                s_iq4[(qw >> 24u) & 0xFu]
            );
            w_hi[u] = sc_pack_i8x4(
                s_iq4[(qw >> 4u)  & 0xFu],
                s_iq4[(qw >> 12u) & 0xFu],
                s_iq4[(qw >> 20u) & 0xFu],
                s_iq4[(qw >> 28u) & 0xFu]
            );
        }
        int d0 = 0;
        for (uint u = 0u; u < 4u; ++u) {
            d0 += dotPacked4x8EXT(int(w_lo[u]), int(x0.qs[u]));
            d0 += dotPacked4x8EXT(int(w_hi[u]), int(x0.qs[4u + u]));
        }
        a0 += dl * float(x0.d) * float(d0);
        if (MAX_M > 1u && M > 1u) {
            int d1 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d1 += dotPacked4x8EXT(int(w_lo[u]), int(x1.qs[u]));
                d1 += dotPacked4x8EXT(int(w_hi[u]), int(x1.qs[4u + u]));
            }
            a1 += dl * float(x1.d) * float(d1);
        }
        if (MAX_M > 2u && M > 2u) {
            int d2 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d2 += dotPacked4x8EXT(int(w_lo[u]), int(x2.qs[u]));
                d2 += dotPacked4x8EXT(int(w_hi[u]), int(x2.qs[4u + u]));
            }
            a2 += dl * float(x2.d) * float(d2);
        }
        if (MAX_M > 3u && M > 3u) {
            int d3 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d3 += dotPacked4x8EXT(int(w_lo[u]), int(x3.qs[u]));
                d3 += dotPacked4x8EXT(int(w_hi[u]), int(x3.qs[4u + u]));
            }
            a3 += dl * float(x3.d) * float(d3);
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
    } else {
        uint nb32 = n_blk << 3u;
        BlockQ8_0 w = BlockQ8_0Buf(w_bda).b[row * nb32 + sb];
        float dw = float(w.d);
        uint wq[8];
        for (uint u = 0u; u < 8u; ++u) {
            wq[u] = uint(w.qs[2u * u]) | (uint(w.qs[2u * u + 1u]) << 16u);
        }
        int d0 = 0;
        for (uint u = 0u; u < 8u; ++u) d0 += dotPacked4x8EXT(int(wq[u]), int(x0.qs[u]));
        a0 += dw * float(x0.d) * float(d0);
        if (MAX_M > 1u && M > 1u) {
            int d1 = 0;
            for (uint u = 0u; u < 8u; ++u) d1 += dotPacked4x8EXT(int(wq[u]), int(x1.qs[u]));
            a1 += dw * float(x1.d) * float(d1);
        }
        if (MAX_M > 2u && M > 2u) {
            int d2 = 0;
            for (uint u = 0u; u < 8u; ++u) d2 += dotPacked4x8EXT(int(wq[u]), int(x2.qs[u]));
            a2 += dw * float(x2.d) * float(d2);
        }
        if (MAX_M > 3u && M > 3u) {
            int d3 = 0;
            for (uint u = 0u; u < 8u; ++u) d3 += dotPacked4x8EXT(int(wq[u]), int(x3.qs[u]));
            a3 += dw * float(x3.d) * float(d3);
        }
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
        /* EXP_CLASS 1 (Q5_K) and 2 (Q8_0) share the exact same format as gate/up */
        dot_gate_up_m4(w_bda, row, sb, n_blk, M, x0, x1, x2, x3, a0, a1, a2, a3);
    }
}

void main() {
    uint lane   = gl_SubgroupInvocationID;
    uint sg_id  = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    uint sg_sz  = gl_SubgroupSize;

    if (EXP_CLASS == 0u && STAGE != 1u) {
        if (gl_LocalInvocationID.x < 16u) s_iq4[gl_LocalInvocationID.x] = KVALUES_IQ4NL[gl_LocalInvocationID.x];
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

        float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        for (uint sb = lane; sb < n_sb; sb += sg_sz) {
            BlockQ8_1 x0 = X.b[t0 * n_sb + sb];
            BlockQ8_1 x1, x2, x3;
            if (MAX_M > 1u && M > 1u) x1 = X.b[t1 * n_sb + sb];
            if (MAX_M > 2u && M > 2u) x2 = X.b[t2 * n_sb + sb];
            if (MAX_M > 3u && M > 3u) x3 = X.b[t3 * n_sb + sb];
            dot_gate_up_m4(gate_bda, row, sb, n_blk, M, x0, x1, x2, x3, g0, g1, g2, g3);
            dot_gate_up_m4(up_bda,   row, sb, n_blk, M, x0, x1, x2, x3, u0, u1, u2, u3);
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

    if (STAGE == 1u) {
        BlockQ8_1Buf X = BlockQ8_1Buf(x_q8_bda);
        F32Buf       O = F32Buf(out_bda);
        uint n_sb  = pc.ff_dim >> 5u;
        uint n_blk = pc.ff_dim >> 8u;

        /* Fast 2-rows-per-Wave32 path (100% lane utilization for ff_dim <= 512!) */
        if (n_sb <= 16u && sg_sz == 32u) {
            uint half_id = lane >> 4u; /* 0 or 1 */
            uint sb      = lane & 15u; /* 0..15 */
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
        return;
    }

    /* STAGE == 2: Single-pass fully fused SwiGLU expert in 1 workgroup (Wave32: 4 subgroups) */
    BlockQ8_1Buf X = BlockQ8_1Buf(x_q8_bda);
    F32Buf       O = F32Buf(out_bda);

    uint n_hid_sb  = pc.hidden >> 5u;
    uint n_hid_blk = pc.hidden >> 8u;
    uint n_ff_sb   = pc.ff_dim >> 5u;
    uint n_ff_blk  = pc.ff_dim >> 8u;

    for (uint row = sg_id; row < pc.ff_dim; row += num_sg) {
        float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        for (uint sb = lane; sb < n_hid_sb; sb += sg_sz) {
            BlockQ8_1 x0 = X.b[sb];
            BlockQ8_1 x1, x2, x3;
            if (M > 1u) x1 = X.b[n_hid_sb + sb];
            if (M > 2u) x2 = X.b[2u * n_hid_sb + sb];
            if (M > 3u) x3 = X.b[3u * n_hid_sb + sb];
            dot_gate_up_m4(gate_bda, row, sb, n_hid_blk, M, x0, x1, x2, x3, g0, g1, g2, g3);
            dot_gate_up_m4(up_bda,   row, sb, n_hid_blk, M, x0, x1, x2, x3, u0, u1, u2, u3);
        }
        g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
        if (M > 1u) { g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
        if (M > 2u) { g2 = subgroupAdd(g2); u2 = subgroupAdd(u2); }
        if (M > 3u) { g3 = subgroupAdd(g3); u3 = subgroupAdd(u3); }
        if (subgroupElect()) {
            s_h[0][row] = sc_silu(g0) * u0;
            if (M > 1u) s_h[1][row] = sc_silu(g1) * u1;
            if (M > 2u) s_h[2][row] = sc_silu(g2) * u2;
            if (M > 3u) s_h[3][row] = sc_silu(g3) * u3;
        }
    }
    barrier();

    for (uint m = 0u; m < M; ++m) {
        for (uint blk = sg_id; blk < n_ff_sb; blk += num_sg) {
            float v    = s_h[m][blk * 32u + lane];
            float amax = subgroupMax(abs(v));
            float d    = amax / 127.0;
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(v * id)), -127, 127);
            int   sumq = subgroupAdd(q);
            uint  q_idx = (lane & 7u) * 4u;
            int   q0 = subgroupShuffle(q, q_idx);
            int   q1 = subgroupShuffle(q, q_idx + 1u);
            int   q2 = subgroupShuffle(q, q_idx + 2u);
            int   q3 = subgroupShuffle(q, q_idx + 3u);
            if (lane < 8u) s_hq[m][blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                s_hq[m][blk].d = sc_to_f16_rte(d);
                s_hq[m][blk].s = sc_to_f16_rte(float(sumq) * d);
            }
        }
    }
    barrier();

    for (uint row = sg_id; row < pc.hidden; row += num_sg) {
        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (uint sb = lane; sb < n_ff_sb; sb += sg_sz) {
            BlockQ8_1 x0 = s_hq[0][sb];
            BlockQ8_1 x1, x2, x3;
            if (M > 1u) x1 = s_hq[1][sb];
            if (M > 2u) x2 = s_hq[2][sb];
            if (M > 3u) x3 = s_hq[3][sb];
            dot_down_m4(down_bda, row, sb, n_ff_blk, M, x0, x1, x2, x3, d0, d1, d2, d3);
        }
        d0 = subgroupAdd(d0);
        if (M > 1u) d1 = subgroupAdd(d1);
        if (M > 2u) d2 = subgroupAdd(d2);
        if (M > 3u) d3 = subgroupAdd(d3);
        if (subgroupElect()) {
            if (accum != 0u) {
                O.d[row] += d0 * rw0;
                if (M > 1u) O.d[pc.hidden + row]      += d1 * rw1;
                if (M > 2u) O.d[2u * pc.hidden + row] += d2 * rw2;
                if (M > 3u) O.d[3u * pc.hidden + row] += d3 * rw3;
            } else {
                O.d[row] = d0 * rw0;
                if (M > 1u) O.d[pc.hidden + row]      = d1 * rw1;
                if (M > 2u) O.d[2u * pc.hidden + row] = d2 * rw2;
                if (M > 3u) O.d[3u * pc.hidden + row] = d3 * rw3;
            }
        }
    }
}
