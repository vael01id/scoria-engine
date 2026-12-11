#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 Q8_0 x Q8_1 GEMV (M = 1..4). 1 subgroup per output row.
 * Dispatch: gx = ceil(N / (128 / subgroup_size)), gy = 1, gz = 1. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 2) const uint MAX_M = 4u;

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

    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y = F32Buf(pc.y_bda);

    uint nb    = pc.K >> 5u;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (pc.pad != 0u) {
        /* Tensor-level 64B-aligned SOA fast path: [N*nb*32B uvec4 qs] then [N*nb*2B f16 d] */
        uint64_t   qs_bda = pc.w_bda + uint64_t(row) * uint64_t(nb) * 32ul;
        uint64_t   d_bda  = pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row) * uint64_t(nb)) * 2ul;
        U32Vec4Buf WQS    = U32Vec4Buf(qs_bda);
        F16Buf     WD     = F16Buf(d_bda);
        for (uint b = lane; b < nb; b += sg_sz) {
            uvec4 q0 = WQS.d[2u * b];
            uvec4 q1 = WQS.d[2u * b + 1u];
            float dw = float(WD.d[b]);

            BlockQ8_1 x0 = X.b[b];
            int i0 = dotPacked4x8EXT(int(q0.x), int(x0.qs[0])) + dotPacked4x8EXT(int(q0.y), int(x0.qs[1]))
                   + dotPacked4x8EXT(int(q0.z), int(x0.qs[2])) + dotPacked4x8EXT(int(q0.w), int(x0.qs[3]))
                   + dotPacked4x8EXT(int(q1.x), int(x0.qs[4])) + dotPacked4x8EXT(int(q1.y), int(x0.qs[5]))
                   + dotPacked4x8EXT(int(q1.z), int(x0.qs[6])) + dotPacked4x8EXT(int(q1.w), int(x0.qs[7]));
            acc0 += dw * float(x0.d) * float(i0);

            if (MAX_M > 1u && pc.M > 1u) {
                BlockQ8_1 x1 = X.b[nb + b];
                int i1 = dotPacked4x8EXT(int(q0.x), int(x1.qs[0])) + dotPacked4x8EXT(int(q0.y), int(x1.qs[1]))
                       + dotPacked4x8EXT(int(q0.z), int(x1.qs[2])) + dotPacked4x8EXT(int(q0.w), int(x1.qs[3]))
                       + dotPacked4x8EXT(int(q1.x), int(x1.qs[4])) + dotPacked4x8EXT(int(q1.y), int(x1.qs[5]))
                       + dotPacked4x8EXT(int(q1.z), int(x1.qs[6])) + dotPacked4x8EXT(int(q1.w), int(x1.qs[7]));
                acc1 += dw * float(x1.d) * float(i1);
            }
            if (MAX_M > 2u && pc.M > 2u) {
                BlockQ8_1 x2 = X.b[2u * nb + b];
                int i2 = dotPacked4x8EXT(int(q0.x), int(x2.qs[0])) + dotPacked4x8EXT(int(q0.y), int(x2.qs[1]))
                       + dotPacked4x8EXT(int(q0.z), int(x2.qs[2])) + dotPacked4x8EXT(int(q0.w), int(x2.qs[3]))
                       + dotPacked4x8EXT(int(q1.x), int(x2.qs[4])) + dotPacked4x8EXT(int(q1.y), int(x2.qs[5]))
                       + dotPacked4x8EXT(int(q1.z), int(x2.qs[6])) + dotPacked4x8EXT(int(q1.w), int(x2.qs[7]));
                acc2 += dw * float(x2.d) * float(i2);
            }
            if (MAX_M > 3u && pc.M > 3u) {
                BlockQ8_1 x3 = X.b[3u * nb + b];
                int i3 = dotPacked4x8EXT(int(q0.x), int(x3.qs[0])) + dotPacked4x8EXT(int(q0.y), int(x3.qs[1]))
                       + dotPacked4x8EXT(int(q0.z), int(x3.qs[2])) + dotPacked4x8EXT(int(q0.w), int(x3.qs[3]))
                       + dotPacked4x8EXT(int(q1.x), int(x3.qs[4])) + dotPacked4x8EXT(int(q1.y), int(x3.qs[5]))
                       + dotPacked4x8EXT(int(q1.z), int(x3.qs[6])) + dotPacked4x8EXT(int(q1.w), int(x3.qs[7]));
                acc3 += dw * float(x3.d) * float(i3);
            }
        }
    } else {
        BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
        uint w_base = row * nb;
        for (uint b = lane; b < nb; b += sg_sz) {
            BlockQ8_0 w = W.b[w_base + b];
            acc0 += sc_dot_q8_0_q8_1(w, X.b[b]);
            if (MAX_M > 1u && pc.M > 1u) acc1 += sc_dot_q8_0_q8_1(w, X.b[nb + b]);
            if (MAX_M > 2u && pc.M > 2u) acc2 += sc_dot_q8_0_q8_1(w, X.b[2u * nb + b]);
            if (MAX_M > 3u && pc.M > 3u) acc3 += sc_dot_q8_0_q8_1(w, X.b[3u * nb + b]);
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
