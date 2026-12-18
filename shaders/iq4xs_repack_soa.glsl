#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* P8-5C: Repack Class A BlockIQ4_XS AoS [n_blks * 136 B] -> 16B-aligned SoA [n_blks * 128 B qs | n_blks * 8 B hdr].
 * Bit-exact lossless, zero extra bytes. Dispatches gate (gy=0) and up (gy=1) in one launch.
 * Dispatch: gx = ceil(max(n_blks0, n_blks1) / 8), gy = 2, gz = 1. Wave32.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t src0_bda;
    uint64_t dst0_bda;
    uint64_t src1_bda;
    uint64_t dst1_bda;
    uint     n_blks0;
    uint     n_blks1;
} pc;

void main() {
    uint is_up  = gl_WorkGroupID.y;
    uint n_blks = (is_up == 0u) ? pc.n_blks0 : pc.n_blks1;
    uint blk    = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (blk >= n_blks) return;

    uint64_t s_bda = (is_up == 0u) ? pc.src0_bda : pc.src1_bda;
    uint64_t d_bda = (is_up == 0u) ? pc.dst0_bda : pc.dst1_bda;
    uint     lane  = gl_SubgroupInvocationID;

    U32Buf SRC = U32Buf(s_bda);
    U32Buf DQS = U32Buf(d_bda);
    U32Buf DHD = U32Buf(d_bda + uint64_t(n_blks) * 128ul);

    uint src_base = blk * 34u;
    if (gl_SubgroupSize == 32u) {
        DQS.d[blk * 32u + lane] = SRC.d[src_base + 2u + lane];
        if (lane < 2u) DHD.d[blk * 2u + lane] = SRC.d[src_base + lane];
    } else {
        for (uint i = lane; i < 32u; i += gl_SubgroupSize) {
            DQS.d[blk * 32u + i] = SRC.d[src_base + 2u + i];
        }
        if (lane < 2u) DHD.d[blk * 2u + lane] = SRC.d[src_base + lane];
    }
}
