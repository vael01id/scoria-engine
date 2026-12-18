#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* P8-5B: Dual-output F16 x F32 GEMV (fuses idx_k_proj + idx_q_proj into 1 launch).
 * Shares identical cur F32 input across both QSA indexer projections. K must be a multiple of 4.
 * Dispatch: gx = ceil((N0 + N1) / (128 / subgroup_size)).
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w0_bda;
    uint64_t w1_bda;
    uint64_t x_bda;
    uint64_t y0_bda;
    uint64_t y1_bda;
    uint     N0;
    uint     N1;
    uint     K;
    uint     M;
} pc;

void main() {
    uint grow = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (grow >= pc.N0 + pc.N1) return;

    uint64_t w_bda, y_bda;
    uint row, N;
    if (grow < pc.N0) {
        w_bda = pc.w0_bda; y_bda = pc.y0_bda; row = grow; N = pc.N0;
    } else {
        w_bda = pc.w1_bda; y_bda = pc.y1_bda; row = grow - pc.N0; N = pc.N1;
    }

    F16Buf     W  = F16Buf(w_bda);
    F32Vec4Buf X4 = F32Vec4Buf(pc.x_bda);
    F32Buf     Y  = F32Buf(y_bda);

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
        Y.d[row] = acc0;
        if (pc.M > 1u) Y.d[N + row]      = acc1;
        if (pc.M > 2u) Y.d[2u * N + row] = acc2;
        if (pc.M > 3u) Y.d[3u * N + row] = acc3;
    }
}
