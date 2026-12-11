#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Tiled M = 1..16 Q8_0 x Q8_1 GEMM for Prefill Phase A (4x fewer backbone DRAM reads!).
 * Supports both LL2 tensor-split 64B-aligned SOA (pc.pad != 0) and AoS (pc.pad == 0).
 * Bit-exact with matvec_q8_0.glsl. Dispatch: gx = ceil(N / 4), gy = 1, gz = 1.
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ8_0 [N, K/32] (tensor-split SOA if pad != 0) */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..16 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void main() {
    uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.N) return;

    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y = F32Buf(pc.y_bda);

    uint nb    = pc.K >> 5u;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;
    uint M     = min(pc.M, 16u);

    float acc[16];
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0;

    if (pc.pad != 0u) {
        uint64_t   qs_bda = pc.w_bda + uint64_t(row) * uint64_t(nb) * 32ul;
        uint64_t   d_bda  = pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row) * uint64_t(nb)) * 2ul;
        U32Vec4Buf WQS    = U32Vec4Buf(qs_bda);
        F16Buf     WD     = F16Buf(d_bda);
        for (uint b = lane; b < nb; b += sg_sz) {
            uvec4 q0 = WQS.d[2u * b];
            uvec4 q1 = WQS.d[2u * b + 1u];
            float dw = float(WD.d[b]);

            for (uint m = 0u; m < M; ++m) {
                BlockQ8_1 xm = X.b[m * nb + b];
                int im = dotPacked4x8EXT(int(q0.x), int(xm.qs[0])) + dotPacked4x8EXT(int(q0.y), int(xm.qs[1]))
                       + dotPacked4x8EXT(int(q0.z), int(xm.qs[2])) + dotPacked4x8EXT(int(q0.w), int(xm.qs[3]))
                       + dotPacked4x8EXT(int(q1.x), int(xm.qs[4])) + dotPacked4x8EXT(int(q1.y), int(xm.qs[5]))
                       + dotPacked4x8EXT(int(q1.z), int(xm.qs[6])) + dotPacked4x8EXT(int(q1.w), int(xm.qs[7]));
                acc[m] += dw * float(xm.d) * float(im);
            }
        }
    } else {
        BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
        uint w_base = row * nb;
        for (uint b = lane; b < nb; b += sg_sz) {
            BlockQ8_0 w = W.b[w_base + b];
            for (uint m = 0u; m < M; ++m) {
                acc[m] += sc_dot_q8_0_q8_1(w, X.b[m * nb + b]);
            }
        }
    }

    for (uint m = 0u; m < M; ++m) acc[m] = subgroupAdd(acc[m]);

    if (subgroupElect()) {
        float sc = pc.scale;
        if (pc.accum != 0u) {
            for (uint m = 0u; m < M; ++m) Y.d[m * pc.N + row] += acc[m] * sc;
        } else {
            for (uint m = 0u; m < M; ++m) Y.d[m * pc.N + row] = acc[m] * sc;
        }
    }
}
