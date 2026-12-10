#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 IQ4_XS x Q8_1 GEMV (M = 1..4). 1 subgroup per output row, 1 lane per 32-elem subblock. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockIQ4_XS [N, K/256] */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..4 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void main() {
    uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.N) return;

    BlockIQ4_XSBuf W = BlockIQ4_XSBuf(pc.w_bda);
    BlockQ8_1Buf   X = BlockQ8_1Buf(pc.x_bda);
    F32Buf         Y = F32Buf(pc.y_bda);

    uint n_sb   = pc.K >> 5u;
    uint n_blk  = pc.K >> 8u;
    uint w_row0 = row * n_blk;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (uint sb = lane; sb < n_sb; sb += sg_sz) {
        uint blk = w_row0 + (sb >> 3u);
        uint ib  = sb & 7u;
        float dw = float(W.b[blk].d);
        uint ls  = ((uint(W.b[blk].scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 0xFu)
                 | (((uint(W.b[blk].scales_h) >> (2u * ib)) & 3u) << 4u);
        float dl = dw * float(int(ls) - 32);

        uint w_lo[4], w_hi[4];
        uint qbase = ib * 4u;
        for (uint u = 0u; u < 4u; ++u) {
            uint qw = W.b[blk].qs[qbase + u];
            w_lo[u] = sc_pack_i8x4(
                KVALUES_IQ4NL[(qw)        & 0xFu],
                KVALUES_IQ4NL[(qw >> 8u)  & 0xFu],
                KVALUES_IQ4NL[(qw >> 16u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 24u) & 0xFu]
            );
            w_hi[u] = sc_pack_i8x4(
                KVALUES_IQ4NL[(qw >> 4u)  & 0xFu],
                KVALUES_IQ4NL[(qw >> 12u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 20u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 28u) & 0xFu]
            );
        }

        BlockQ8_1 x0 = X.b[sb];
        int d0 = 0;
        for (uint u = 0u; u < 4u; ++u) {
            d0 += dotPacked4x8EXT(int(w_lo[u]), int(x0.qs[u]));
            d0 += dotPacked4x8EXT(int(w_hi[u]), int(x0.qs[4u + u]));
        }
        acc0 += dl * float(x0.d) * float(d0);

        if (pc.M > 1u) {
            BlockQ8_1 x1 = X.b[n_sb + sb];
            int d1 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d1 += dotPacked4x8EXT(int(w_lo[u]), int(x1.qs[u]));
                d1 += dotPacked4x8EXT(int(w_hi[u]), int(x1.qs[4u + u]));
            }
            acc1 += dl * float(x1.d) * float(d1);
        }
        if (pc.M > 2u) {
            BlockQ8_1 x2 = X.b[2u * n_sb + sb];
            int d2 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d2 += dotPacked4x8EXT(int(w_lo[u]), int(x2.qs[u]));
                d2 += dotPacked4x8EXT(int(w_hi[u]), int(x2.qs[4u + u]));
            }
            acc2 += dl * float(x2.d) * float(d2);
        }
        if (pc.M > 3u) {
            BlockQ8_1 x3 = X.b[3u * n_sb + sb];
            int d3 = 0;
            for (uint u = 0u; u < 4u; ++u) {
                d3 += dotPacked4x8EXT(int(w_lo[u]), int(x3.qs[u]));
                d3 += dotPacked4x8EXT(int(w_hi[u]), int(x3.qs[4u + u]));
            }
            acc3 += dl * float(x3.d) * float(d3);
        }
    }

    acc0 = subgroupAdd(acc0);
    if (pc.M > 1u) acc1 = subgroupAdd(acc1);
    if (pc.M > 2u) acc2 = subgroupAdd(acc2);
    if (pc.M > 3u) acc3 = subgroupAdd(acc3);

    if (subgroupElect()) {
        float sc = pc.scale;
        if (pc.accum != 0u) {
            Y.d[row] += acc0 * sc;
            if (pc.M > 1u) Y.d[pc.N + row]      += acc1 * sc;
            if (pc.M > 2u) Y.d[2u * pc.N + row] += acc2 * sc;
            if (pc.M > 3u) Y.d[3u * pc.N + row] += acc3 * sc;
        } else {
            Y.d[row] = acc0 * sc;
            if (pc.M > 1u) Y.d[pc.N + row]      = acc1 * sc;
            if (pc.M > 2u) Y.d[2u * pc.N + row] = acc2 * sc;
            if (pc.M > 3u) Y.d[3u * pc.N + row] = acc3 * sc;
        }
    }
}
