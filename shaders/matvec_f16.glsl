#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 F16 x F32 GEMV (M = 1..4, F32 accumulation). K must be a multiple of 4. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* F16 [N, K] */
    uint64_t x_bda; /* F32 [M, K] */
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

    F16Buf     W  = F16Buf(pc.w_bda);
    F32Vec4Buf X4 = F32Vec4Buf(pc.x_bda);
    F32Buf     Y  = F32Buf(pc.y_bda);

    uint k4     = pc.K >> 2u;
    uint w_row0 = row * pc.K;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
        uint off = w_row0 + (i4 << 2u);
        vec4 wv = vec4(
            float(W.d[off]),
            float(W.d[off + 1u]),
            float(W.d[off + 2u]),
            float(W.d[off + 3u])
        );
        acc0 += dot(wv, X4.d[i4]);
        if (pc.M > 1u) acc1 += dot(wv, X4.d[k4 + i4]);
        if (pc.M > 2u) acc2 += dot(wv, X4.d[2u * k4 + i4]);
        if (pc.M > 3u) acc3 += dot(wv, X4.d[3u * k4 + i4]);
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
