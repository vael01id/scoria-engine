#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint     n_vec4; /* total 16-byte uvec4 elements */
    uint     stride; /* grid stride in uvec4 */
} pc;

void main() {
    U32Vec4Buf src = U32Vec4Buf(pc.src_bda);
    U32Buf     dst = U32Buf(pc.dst_bda);

    uint gid = gl_GlobalInvocationID.x;
    uint step = gl_NumWorkGroups.x * gl_WorkGroupSize.x;

    uvec4 acc0 = uvec4(0u);
    uvec4 acc1 = uvec4(0u);
    uint idx = gid;
    uint lim = pc.n_vec4;

    for (; idx + step < lim; idx += 2u * step) {
        acc0 ^= src.d[idx];
        acc1 ^= src.d[idx + step];
    }
    for (; idx < lim; idx += step) {
        acc0 ^= src.d[idx];
    }

    uvec4 acc = acc0 ^ acc1;
    uint lane_val = acc.x ^ acc.y ^ acc.z ^ acc.w;
    uint sg_val   = subgroupXor(lane_val);

    if (subgroupElect()) {
        uint slot = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
        dst.d[slot] = sg_val;
    }
}
