#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 Q8_0 x Q8_1 GEMV (M = 1..4). 1 subgroup per output row.
 * Dispatch: gx = ceil(N / (128 / subgroup_size)), gy = 1, gz = 1. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ8_0 [N, K/32] */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..4 */
    uint     accum; /* 0 = store, 1 = add */
    float    scale;
    uint     pad;
} pc;

void main() {
    uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.N) return;

    BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y = F32Buf(pc.y_bda);

    uint nb     = pc.K >> 5u;
    uint w_base = row * nb;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (uint b = lane; b < nb; b += sg_sz) {
        BlockQ8_0 w = W.b[w_base + b];
        acc0 += sc_dot_q8_0_q8_1(w, X.b[b]);
        if (pc.M > 1u) acc1 += sc_dot_q8_0_q8_1(w, X.b[nb + b]);
        if (pc.M > 2u) acc2 += sc_dot_q8_0_q8_1(w, X.b[2u * nb + b]);
        if (pc.M > 3u) acc3 += sc_dot_q8_0_q8_1(w, X.b[3u * nb + b]);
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
