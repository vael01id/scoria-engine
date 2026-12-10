#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Quantize M x K F32 activations into packed Q8_1 blocks (32 elems/block: f16 d, f16 s, int8[32]).
 * Dispatch: gx = K / 32, gy = M, gz = 1. Use subgroup_size = 32 (Wave32). */
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t src_bda; /* F32 [M, K] */
    uint64_t dst_bda; /* BlockQ8_1 [M, K/32] */
    uint     K;
    uint     M;
} pc;

void main() {
    uint blk = gl_WorkGroupID.x;
    uint m   = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint nb  = pc.K >> 5u;
    if (blk >= nb || m >= pc.M) return;

    F32Buf       src = F32Buf(pc.src_bda);
    BlockQ8_1Buf dst = BlockQ8_1Buf(pc.dst_bda);

    float v    = src.d[m * pc.K + blk * 32u + tid];
    float amax = subgroupMax(abs(v));
    float d    = amax / 127.0;
    float id   = (d != 0.0) ? (1.0 / d) : 0.0;
    int   q    = clamp(int(round(v * id)), -127, 127);
    int   sumq = subgroupAdd(q);
    uint  qi   = (tid & 7u) * 4u;
    int   q0   = subgroupShuffle(q, qi);
    int   q1   = subgroupShuffle(q, qi + 1u);
    int   q2   = subgroupShuffle(q, qi + 2u);
    int   q3   = subgroupShuffle(q, qi + 3u);

    uint out_blk = m * nb + blk;
    if (tid < 8u) dst.b[out_blk].qs[tid] = sc_pack_i8x4(q0, q1, q2, q3);
    if (tid == 0u) {
        dst.b[out_blk].d = sc_to_f16_rte(d);
        dst.b[out_blk].s = sc_to_f16_rte(float(sumq) * d);
    }
}
