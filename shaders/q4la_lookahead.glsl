#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Qwen4-Lookahead 4-stream HC cross-layer router (Wave32, 0-bit lossless Mode A).
 *
 * Math per target layer L (1..39):
 *   feat  = [RMSNorm_per_stream(hc[M,4,2048], eps=1e-6), LayerNorm(z_prev[M,256], eps=1e-5)]
 *   u_out = feat[M,8448] @ U_i8[64,8448]^T * u_scale[64]
 *   z_hat = x_scale * z_anchor[M,256] + u_out[M,64] @ V_f16[256,64]^T + bias[256]
 *
 * Modes:
 *   0: norm_feat  (gx = M)     -> feat_f16 [M, 8448]
 *   1: proj_u     (gx = 16)    -> u_out    [M, 64]    (4 rank rows/WG, 1 subgroup/row, Wave32)
 *   2: proj_v_out (gx = M)     -> out      [M, 256]   (+ optional Tutti coherent fence)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t hc_bda;
    uint64_t z_prev_bda;
    uint64_t feat_bda;
    uint64_t u_i8_bda;
    uint64_t u_scale_bda;
    uint64_t u_out_bda;
    uint64_t v_f16_bda;
    uint64_t bias_bda;
    uint64_t z_anchor_bda;
    uint64_t out_bda;
    uint64_t fence_bda;
    uint64_t fence_cnt_bda;
    uint64_t fence_seq;
    float    x_scale;
    uint     M;
    uint     mode;
    uint     pad;
} pc;

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32BufRO {
    uint d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer UVec2BufRO {
    uvec2 d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer UVec2Buf {
    uvec2 d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent volatile buffer CoherentU64Buf {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent volatile buffer CoherentU32Buf {
    uint d[];
};

shared float s_sg[8];
shared float s_u[256];

const uint Q4LA_HC       = 4u;
const uint Q4LA_HIDDEN   = 2048u;
const uint Q4LA_EXPERTS  = 256u;
const uint Q4LA_RANK     = 64u;
const uint Q4LA_FEAT_DIM = 8448u;
const uint Q4LA_FEAT_V4  = 2112u; /* 8448 / 4 */

void main() {
    uint tid = gl_LocalInvocationID.x;

    if (pc.mode == 0u) {
        uint m = gl_WorkGroupID.x;
        if (m >= pc.M) return;

        F32Vec4Buf HC4 = F32Vec4Buf(pc.hc_bda);
        F32Buf     ZP  = F32Buf(pc.z_prev_bda);
        UVec2Buf   F4  = UVec2Buf(pc.feat_bda);
        uint f4_base   = m * Q4LA_FEAT_V4;

        /* 4 streams x 2048 F32 -> per-stream RMSNorm (eps=1e-6) -> F16 */
        for (uint s = 0u; s < Q4LA_HC; ++s) {
            uint h4_base = ((m * Q4LA_HC + s) * Q4LA_HIDDEN) >> 2u;
            vec4 rv[4];
            float ss = 0.0;
            for (uint k = 0u; k < 4u; ++k) {
                uint i4 = (k << 7u) + tid;
                vec4 v  = HC4.d[h4_base + i4];
                rv[k] = v;
                ss += dot(v, v);
            }
            ss = subgroupAdd(ss);
            if (subgroupElect()) s_sg[gl_SubgroupID] = ss;
            barrier();
            float tot = s_sg[0];
            for (uint g = 1u; g < gl_NumSubgroups; ++g) tot += s_sg[g];
            barrier();
            float inv = inversesqrt(tot * (1.0 / 2048.0) + 1e-6);

            uint out4 = f4_base + (s * (Q4LA_HIDDEN >> 2u));
            for (uint k = 0u; k < 4u; ++k) {
                uint i4 = (k << 7u) + tid;
                vec4 y  = rv[k] * inv;
                F4.d[out4 + i4] = uvec2(packHalf2x16(y.xy), packHalf2x16(y.zw));
            }
        }

        /* z_prev [256] -> LayerNorm (eps=1e-5) -> F16 at offset 8192 */
        uint z_base = m * Q4LA_EXPERTS;
        float z0 = ZP.d[z_base + tid];
        float z1 = ZP.d[z_base + tid + 128u];
        float sum = subgroupAdd(z0 + z1);
        if (subgroupElect()) s_sg[gl_SubgroupID] = sum;
        barrier();
        float mu = s_sg[0];
        for (uint g = 1u; g < gl_NumSubgroups; ++g) mu += s_sg[g];
        mu *= (1.0 / 256.0);
        barrier();

        float d0 = z0 - mu;
        float d1 = z1 - mu;
        float vsum = subgroupAdd(d0 * d0 + d1 * d1);
        if (subgroupElect()) s_sg[gl_SubgroupID] = vsum;
        barrier();
        float var = s_sg[0];
        for (uint g = 1u; g < gl_NumSubgroups; ++g) var += s_sg[g];
        float inv_z = inversesqrt(var * (1.0 / 256.0) + 1e-5);

        uint z_out4 = f4_base + 2048u; /* 8192 / 4 */
        s_u[tid]        = d0 * inv_z;
        s_u[tid + 128u] = d1 * inv_z;
        barrier();
        if (tid < 64u) {
            uint qb = tid << 2u;
            F4.d[z_out4 + tid] = uvec2(
                packHalf2x16(vec2(s_u[qb],      s_u[qb + 1u])),
                packHalf2x16(vec2(s_u[qb + 2u], s_u[qb + 3u]))
            );
        }
        return;
    }

    if (pc.mode == 1u) {
        uint sg   = gl_SubgroupID;
        uint lane = gl_SubgroupInvocationID;
        uint r    = gl_WorkGroupID.x * gl_NumSubgroups + sg;
        if (r >= Q4LA_RANK) return;

        U32BufRO   W4 = U32BufRO(pc.u_i8_bda);
        UVec2BufRO F4 = UVec2BufRO(pc.feat_bda);
        F32Buf     SC = F32Buf(pc.u_scale_bda);
        F32Buf     UO = F32Buf(pc.u_out_bda);

        uint w_base = r * Q4LA_FEAT_V4;
        uint M_lim  = (pc.M <= 4u) ? pc.M : 4u;
        float acc[4];
        acc[0] = 0.0; acc[1] = 0.0; acc[2] = 0.0; acc[3] = 0.0;

        for (uint c = lane; c < Q4LA_FEAT_V4; c += gl_SubgroupSize) {
            int pk = int(W4.d[w_base + c]);
            vec4 w4 = vec4(
                float(bitfieldExtract(pk, 0, 8)),
                float(bitfieldExtract(pk, 8, 8)),
                float(bitfieldExtract(pk, 16, 8)),
                float(bitfieldExtract(pk, 24, 8))
            );
            for (uint m = 0u; m < M_lim; ++m) {
                uvec2 fv = F4.d[m * Q4LA_FEAT_V4 + c];
                vec4  f4 = vec4(unpackHalf2x16(fv.x), unpackHalf2x16(fv.y));
                acc[m] += dot(w4, f4);
            }
        }
        float sc = SC.d[r];
        for (uint m = 0u; m < M_lim; ++m) {
            float tot = subgroupAdd(acc[m]);
            if (lane == 0u) UO.d[m * Q4LA_RANK + r] = tot * sc;
        }
        return;
    }

    if (pc.mode == 2u) {
        uint m = gl_WorkGroupID.x;
        if (m >= pc.M) return;

        F32Buf     UO  = F32Buf(pc.u_out_bda);
        UVec2BufRO V4  = UVec2BufRO(pc.v_f16_bda);
        F32Buf     B   = F32Buf(pc.bias_bda);
        F32Buf     ZA  = F32Buf(pc.z_anchor_bda);
        F32Buf     OUT = F32Buf(pc.out_bda);

        if (tid < Q4LA_RANK) s_u[tid] = UO.d[m * Q4LA_RANK + tid];
        barrier();

        const uint r4_cnt = Q4LA_RANK >> 2u; /* 16 */
        for (uint rep = 0u; rep < 2u; ++rep) {
            uint e = tid + rep * 128u;
            uint vb = e * r4_cnt;
            float acc = 0.0;
            for (uint i = 0u; i < r4_cnt; ++i) {
                uvec2 pv = V4.d[vb + i];
                vec4  v4 = vec4(unpackHalf2x16(pv.x), unpackHalf2x16(pv.y));
                uint  rb = i << 2u;
                vec4  u4 = vec4(s_u[rb], s_u[rb + 1u], s_u[rb + 2u], s_u[rb + 3u]);
                acc += dot(v4, u4);
            }
            OUT.d[m * Q4LA_EXPERTS + e] = pc.x_scale * ZA.d[m * Q4LA_EXPERTS + e] + acc + B.d[e];
        }

        if (tid == 0u && pc.fence_bda != 0ul) {
            memoryBarrierBuffer();
            uint done = 1u;
            if (pc.M > 1u && pc.fence_cnt_bda != 0ul) {
                done = atomicAdd(CoherentU32Buf(pc.fence_cnt_bda).d[0], 1u) + 1u;
                if (done == pc.M) {
                    CoherentU32Buf(pc.fence_cnt_bda).d[0] = 0u;
                }
            }
            if (done == pc.M) {
                CoherentU64Buf(pc.fence_bda).d[0] = pc.fence_seq;
            }
        }
    }
}
