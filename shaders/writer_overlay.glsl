#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Rank-1 writer projection overlay (lxe/q4x uncensored 8 KB vector):
 *   y[m, i] -= scale * dot(r, y[m, :]) * r[i]
 * Dispatch: gx = M (tokens), 128 threads = 4 Wave32. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t y_bda;
    uint64_t r_bda;
    uint     D;
    uint     M;
    float    scale;
    uint     pad0;
} pc;

shared float s_sum[4];

void main() {
    uint m = gl_WorkGroupID.x;
    if (m >= pc.M) return;
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint n4   = pc.D >> 2u;

    F32Vec4Buf Y = F32Vec4Buf(pc.y_bda + uint64_t(m) * uint64_t(pc.D) * 4ul);
    F32Vec4Buf R = F32Vec4Buf(pc.r_bda);

    float ldot = 0.0;
    for (uint i = sg * 32u + lane; i < n4; i += 128u) {
        ldot += dot(Y.d[i], R.d[i]);
    }
    ldot = subgroupAdd(ldot);
    if (subgroupElect()) s_sum[sg] = ldot;
    barrier();

    float alpha = pc.scale * (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    for (uint i = sg * 32u + lane; i < n4; i += 128u) {
        Y.d[i] -= alpha * R.d[i];
    }
}
