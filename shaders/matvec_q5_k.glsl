#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 Q5_K x Q8_1 GEMV (M = 1..4). 1 subgroup per output row, 1 lane per 32-elem subblock. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 2) const uint MAX_M = 4u;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ5_K [N, K/256] */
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

    BlockQ5_KBuf W  = BlockQ5_KBuf(pc.w_bda);
    U32Vec4Buf   W4 = U32Vec4Buf(pc.w_bda);
    BlockQ8_1Buf X  = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y  = F32Buf(pc.y_bda);

    uint n_sb   = pc.K >> 5u;
    uint n_blk  = pc.K >> 8u;
    uint w_row0 = row * n_blk;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;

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
        uint nsh    = (is & 1u) * 4u;
        uint h4_idx = blk * 11u + 1u;
        uint q4_idx = blk * 11u + 3u + (is & 6u);

        /* 4x 128-bit uvec4 loads (BlockQ5_K = 176 B = 11 x 16 B, qh at +16 B, qs at +48 B) */
        uvec4 r0 = ((W4.d[q4_idx]      >> nsh) & uvec4(0x0F0F0F0Fu)) | (((W4.d[h4_idx]      >> is) & uvec4(0x01010101u)) << 4u);
        uvec4 r1 = ((W4.d[q4_idx + 1u] >> nsh) & uvec4(0x0F0F0F0Fu)) | (((W4.d[h4_idx + 1u] >> is) & uvec4(0x01010101u)) << 4u);

        BlockQ8_1 x0 = X.b[sb];
        int d0 = dotPacked4x8EXT(int(r0.x), int(x0.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x0.qs[1]))
               + dotPacked4x8EXT(int(r0.z), int(x0.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x0.qs[3]))
               + dotPacked4x8EXT(int(r1.x), int(x0.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x0.qs[5]))
               + dotPacked4x8EXT(int(r1.z), int(x0.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x0.qs[7]));
        acc0 += ds * float(x0.d) * float(d0) - ms * float(x0.s);

        if (MAX_M > 1u && pc.M > 1u) {
            BlockQ8_1 x1 = X.b[n_sb + sb];
            int d1 = dotPacked4x8EXT(int(r0.x), int(x1.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x1.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x1.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x1.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x1.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x1.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x1.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x1.qs[7]));
            acc1 += ds * float(x1.d) * float(d1) - ms * float(x1.s);
        }
        if (MAX_M > 2u && pc.M > 2u) {
            BlockQ8_1 x2 = X.b[2u * n_sb + sb];
            int d2 = dotPacked4x8EXT(int(r0.x), int(x2.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x2.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x2.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x2.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x2.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x2.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x2.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x2.qs[7]));
            acc2 += ds * float(x2.d) * float(d2) - ms * float(x2.s);
        }
        if (MAX_M > 3u && pc.M > 3u) {
            BlockQ8_1 x3 = X.b[3u * n_sb + sb];
            int d3 = dotPacked4x8EXT(int(r0.x), int(x3.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x3.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(x3.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x3.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(x3.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x3.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(x3.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x3.qs[7]));
            acc3 += ds * float(x3.d) * float(d3) - ms * float(x3.s);
        }
    }

    acc0 = subgroupAdd(acc0);
    if (MAX_M > 1u && pc.M > 1u) acc1 = subgroupAdd(acc1);
    if (MAX_M > 2u && pc.M > 2u) acc2 = subgroupAdd(acc2);
    if (MAX_M > 3u && pc.M > 3u) acc3 = subgroupAdd(acc3);

    if (subgroupElect()) {
        float sc = pc.scale;
        if (pc.accum != 0u) {
            Y.d[row] += acc0 * sc;
            if (MAX_M > 1u && pc.M > 1u) Y.d[pc.N + row]      += acc1 * sc;
            if (MAX_M > 2u && pc.M > 2u) Y.d[2u * pc.N + row] += acc2 * sc;
            if (MAX_M > 3u && pc.M > 3u) Y.d[3u * pc.N + row] += acc3 * sc;
        } else {
            Y.d[row] = acc0 * sc;
            if (MAX_M > 1u && pc.M > 1u) Y.d[pc.N + row]      = acc1 * sc;
            if (MAX_M > 2u && pc.M > 2u) Y.d[2u * pc.N + row] = acc2 * sc;
            if (MAX_M > 3u && pc.M > 3u) Y.d[3u * pc.N + row] = acc3 * sc;
        }
    }
}
