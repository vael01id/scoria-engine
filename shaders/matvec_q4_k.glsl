#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 Q4_K x Q8_1 GEMV (M = 1..4). 1 subgroup per output row, 1 lane per 32-elem subblock.
 * Dispatch: gx = ceil(N / (128 / subgroup_size)), gy = 1, gz = 1. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ4_K [N, K/256] */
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

    BlockQ4_KBuf W = BlockQ4_KBuf(pc.w_bda);
    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y = F32Buf(pc.y_bda);

    uint n_sb    = pc.K >> 5u; /* 32-elem subblocks */
    uint n_blk   = pc.K >> 8u; /* 256-elem Q4_K superblocks */
    uint w_row0  = row * n_blk;
    uint lane    = gl_SubgroupInvocationID;
    uint sg_sz   = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (uint sb = lane; sb < n_sb; sb += sg_sz) {
        uint blk = w_row0 + (sb >> 3u);
        uint is  = sb & 7u;
        float dw   = float(W.b[blk].d);
        float dmin = float(W.b[blk].dmin);
        uint sc, mn;
        sc_get_scale_min_k4(is, W.b[blk].scales, sc, mn);
        float ds = dw * float(sc);
        float ms = dmin * float(mn);
        uint qbase = (is >> 1u) * 8u;
        uint sh    = (is & 1u) * 4u;

        /* Load 8 weight words ONCE, amortize over M = 1..4 tokens */
        uint wq[8];
        for (uint u = 0u; u < 8u; ++u) {
            wq[u] = (W.b[blk].qs[qbase + u] >> sh) & 0x0F0F0F0Fu;
        }

        BlockQ8_1 x0 = X.b[sb];
        int d0 = 0;
        for (uint u = 0u; u < 8u; ++u) d0 += dotPacked4x8EXT(int(wq[u]), int(x0.qs[u]));
        acc0 += ds * float(x0.d) * float(d0) - ms * float(x0.s);

        if (pc.M > 1u) {
            BlockQ8_1 x1 = X.b[n_sb + sb];
            int d1 = 0;
            for (uint u = 0u; u < 8u; ++u) d1 += dotPacked4x8EXT(int(wq[u]), int(x1.qs[u]));
            acc1 += ds * float(x1.d) * float(d1) - ms * float(x1.s);
        }
        if (pc.M > 2u) {
            BlockQ8_1 x2 = X.b[2u * n_sb + sb];
            int d2 = 0;
            for (uint u = 0u; u < 8u; ++u) d2 += dotPacked4x8EXT(int(wq[u]), int(x2.qs[u]));
            acc2 += ds * float(x2.d) * float(d2) - ms * float(x2.s);
        }
        if (pc.M > 3u) {
            BlockQ8_1 x3 = X.b[3u * n_sb + sb];
            int d3 = 0;
            for (uint u = 0u; u < 8u; ++u) d3 += dotPacked4x8EXT(int(wq[u]), int(x3.qs[u]));
            acc3 += ds * float(x3.d) * float(d3) - ms * float(x3.s);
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
