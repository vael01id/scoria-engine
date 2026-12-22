#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Wave32/64 F32 x F32 GEMV (M = 1..4), TILE_M64 4-Wave Shared-Weight (M = 1..64),
 * and TILE_M8 (TILE_M64=2, 1 row/subgroup, 0 dead waves for M = 1..8).
 * K must be a multiple of 4. Default TILE_M64 = 0 keeps test_vk_kernels & decode bit-exact. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 5) const uint TILE_M64 = 0u;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* F32 [N, K] */
    uint64_t x_bda; /* F32 [M, K] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..4 (TILE_M64=0) or 1..64 (TILE_M64=1) */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void main() {
    F32Vec4Buf W4 = F32Vec4Buf(pc.w_bda);
    F32Vec4Buf X4 = F32Vec4Buf(pc.x_bda);
    F32Buf     Y  = F32Buf(pc.y_bda);

    uint k4    = pc.K >> 2u;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;

    if (TILE_M64 == 2u) {
        /* 100% subgroup occupancy for M = 1..8: 1 row per subgroup, shared X4 in L0/L1. */
        uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
        if (row >= pc.N) return;
        uint m_cnt  = min(pc.M, 8u);
        uint w_row0 = row * k4;
        vec4 a0 = vec4(0.0), a1 = vec4(0.0);
        for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
            vec4 wv = W4.d[w_row0 + i4];
            a0.x += dot(wv, X4.d[0u * k4 + i4]);
            if (m_cnt > 1u) a0.y += dot(wv, X4.d[1u * k4 + i4]);
            if (m_cnt > 2u) a0.z += dot(wv, X4.d[2u * k4 + i4]);
            if (m_cnt > 3u) a0.w += dot(wv, X4.d[3u * k4 + i4]);
            if (m_cnt > 4u) a1.x += dot(wv, X4.d[4u * k4 + i4]);
            if (m_cnt > 5u) a1.y += dot(wv, X4.d[5u * k4 + i4]);
            if (m_cnt > 6u) a1.z += dot(wv, X4.d[6u * k4 + i4]);
            if (m_cnt > 7u) a1.w += dot(wv, X4.d[7u * k4 + i4]);
        }
        a0 = vec4(subgroupAdd(a0.x), subgroupAdd(a0.y), subgroupAdd(a0.z), subgroupAdd(a0.w));
        a1 = vec4(subgroupAdd(a1.x), subgroupAdd(a1.y), subgroupAdd(a1.z), subgroupAdd(a1.w));
        if (subgroupElect()) {
            float sc = pc.scale;
            if (pc.accum != 0u) {
                Y.d[0u * pc.N + row] += a0.x * sc;
                if (m_cnt > 1u) Y.d[1u * pc.N + row] += a0.y * sc;
                if (m_cnt > 2u) Y.d[2u * pc.N + row] += a0.z * sc;
                if (m_cnt > 3u) Y.d[3u * pc.N + row] += a0.w * sc;
                if (m_cnt > 4u) Y.d[4u * pc.N + row] += a1.x * sc;
                if (m_cnt > 5u) Y.d[5u * pc.N + row] += a1.y * sc;
                if (m_cnt > 6u) Y.d[6u * pc.N + row] += a1.z * sc;
                if (m_cnt > 7u) Y.d[7u * pc.N + row] += a1.w * sc;
            } else {
                Y.d[0u * pc.N + row] = a0.x * sc;
                if (m_cnt > 1u) Y.d[1u * pc.N + row] = a0.y * sc;
                if (m_cnt > 2u) Y.d[2u * pc.N + row] = a0.z * sc;
                if (m_cnt > 3u) Y.d[3u * pc.N + row] = a0.w * sc;
                if (m_cnt > 4u) Y.d[4u * pc.N + row] = a1.x * sc;
                if (m_cnt > 5u) Y.d[5u * pc.N + row] = a1.y * sc;
                if (m_cnt > 6u) Y.d[6u * pc.N + row] = a1.z * sc;
                if (m_cnt > 7u) Y.d[7u * pc.N + row] = a1.w * sc;
            }
        }
        return;
    }

    if (TILE_M64 != 0u) {
        uint row = gl_WorkGroupID.x;
        if (row >= pc.N) return;
        uint m_start = gl_SubgroupID * 16u;
        if (m_start >= pc.M) return;
        uint m_cnt  = min(pc.M - m_start, 16u);
        uint w_row0 = row * k4;
        uint xb     = m_start * k4;

        if (m_cnt == 16u) {
            vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
            for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
                vec4 wv = W4.d[w_row0 + i4];
                a0.x += dot(wv, X4.d[xb +  0u * k4 + i4]);
                a0.y += dot(wv, X4.d[xb +  1u * k4 + i4]);
                a0.z += dot(wv, X4.d[xb +  2u * k4 + i4]);
                a0.w += dot(wv, X4.d[xb +  3u * k4 + i4]);
                a1.x += dot(wv, X4.d[xb +  4u * k4 + i4]);
                a1.y += dot(wv, X4.d[xb +  5u * k4 + i4]);
                a1.z += dot(wv, X4.d[xb +  6u * k4 + i4]);
                a1.w += dot(wv, X4.d[xb +  7u * k4 + i4]);
                a2.x += dot(wv, X4.d[xb +  8u * k4 + i4]);
                a2.y += dot(wv, X4.d[xb +  9u * k4 + i4]);
                a2.z += dot(wv, X4.d[xb + 10u * k4 + i4]);
                a2.w += dot(wv, X4.d[xb + 11u * k4 + i4]);
                a3.x += dot(wv, X4.d[xb + 12u * k4 + i4]);
                a3.y += dot(wv, X4.d[xb + 13u * k4 + i4]);
                a3.z += dot(wv, X4.d[xb + 14u * k4 + i4]);
                a3.w += dot(wv, X4.d[xb + 15u * k4 + i4]);
            }
            a0 = vec4(subgroupAdd(a0.x), subgroupAdd(a0.y), subgroupAdd(a0.z), subgroupAdd(a0.w));
            a1 = vec4(subgroupAdd(a1.x), subgroupAdd(a1.y), subgroupAdd(a1.z), subgroupAdd(a1.w));
            a2 = vec4(subgroupAdd(a2.x), subgroupAdd(a2.y), subgroupAdd(a2.z), subgroupAdd(a2.w));
            a3 = vec4(subgroupAdd(a3.x), subgroupAdd(a3.y), subgroupAdd(a3.z), subgroupAdd(a3.w));
            if (subgroupElect()) {
                float sc = pc.scale;
                if (pc.accum != 0u) {
                    Y.d[(m_start +  0u) * pc.N + row] += a0.x * sc; Y.d[(m_start +  1u) * pc.N + row] += a0.y * sc;
                    Y.d[(m_start +  2u) * pc.N + row] += a0.z * sc; Y.d[(m_start +  3u) * pc.N + row] += a0.w * sc;
                    Y.d[(m_start +  4u) * pc.N + row] += a1.x * sc; Y.d[(m_start +  5u) * pc.N + row] += a1.y * sc;
                    Y.d[(m_start +  6u) * pc.N + row] += a1.z * sc; Y.d[(m_start +  7u) * pc.N + row] += a1.w * sc;
                    Y.d[(m_start +  8u) * pc.N + row] += a2.x * sc; Y.d[(m_start +  9u) * pc.N + row] += a2.y * sc;
                    Y.d[(m_start + 10u) * pc.N + row] += a2.z * sc; Y.d[(m_start + 11u) * pc.N + row] += a2.w * sc;
                    Y.d[(m_start + 12u) * pc.N + row] += a3.x * sc; Y.d[(m_start + 13u) * pc.N + row] += a3.y * sc;
                    Y.d[(m_start + 14u) * pc.N + row] += a3.z * sc; Y.d[(m_start + 15u) * pc.N + row] += a3.w * sc;
                } else {
                    Y.d[(m_start +  0u) * pc.N + row] = a0.x * sc; Y.d[(m_start +  1u) * pc.N + row] = a0.y * sc;
                    Y.d[(m_start +  2u) * pc.N + row] = a0.z * sc; Y.d[(m_start +  3u) * pc.N + row] = a0.w * sc;
                    Y.d[(m_start +  4u) * pc.N + row] = a1.x * sc; Y.d[(m_start +  5u) * pc.N + row] = a1.y * sc;
                    Y.d[(m_start +  6u) * pc.N + row] = a1.z * sc; Y.d[(m_start +  7u) * pc.N + row] = a1.w * sc;
                    Y.d[(m_start +  8u) * pc.N + row] = a2.x * sc; Y.d[(m_start +  9u) * pc.N + row] = a2.y * sc;
                    Y.d[(m_start + 10u) * pc.N + row] = a2.z * sc; Y.d[(m_start + 11u) * pc.N + row] = a2.w * sc;
                    Y.d[(m_start + 12u) * pc.N + row] = a3.x * sc; Y.d[(m_start + 13u) * pc.N + row] = a3.y * sc;
                    Y.d[(m_start + 14u) * pc.N + row] = a3.z * sc; Y.d[(m_start + 15u) * pc.N + row] = a3.w * sc;
                }
            }
            return;
        }

        if (m_cnt <= 8u) {
            vec4 a0 = vec4(0.0), a1 = vec4(0.0);
            for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
                vec4 wv = W4.d[w_row0 + i4];
                a0.x += dot(wv, X4.d[xb + 0u * k4 + i4]);
                if (m_cnt > 1u) a0.y += dot(wv, X4.d[xb + 1u * k4 + i4]);
                if (m_cnt > 2u) a0.z += dot(wv, X4.d[xb + 2u * k4 + i4]);
                if (m_cnt > 3u) a0.w += dot(wv, X4.d[xb + 3u * k4 + i4]);
                if (m_cnt > 4u) a1.x += dot(wv, X4.d[xb + 4u * k4 + i4]);
                if (m_cnt > 5u) a1.y += dot(wv, X4.d[xb + 5u * k4 + i4]);
                if (m_cnt > 6u) a1.z += dot(wv, X4.d[xb + 6u * k4 + i4]);
                if (m_cnt > 7u) a1.w += dot(wv, X4.d[xb + 7u * k4 + i4]);
            }
            a0 = vec4(subgroupAdd(a0.x), subgroupAdd(a0.y), subgroupAdd(a0.z), subgroupAdd(a0.w));
            a1 = vec4(subgroupAdd(a1.x), subgroupAdd(a1.y), subgroupAdd(a1.z), subgroupAdd(a1.w));
            if (subgroupElect()) {
                float sc = pc.scale;
                if (pc.accum != 0u) {
                    Y.d[(m_start + 0u) * pc.N + row] += a0.x * sc;
                    if (m_cnt > 1u) Y.d[(m_start + 1u) * pc.N + row] += a0.y * sc;
                    if (m_cnt > 2u) Y.d[(m_start + 2u) * pc.N + row] += a0.z * sc;
                    if (m_cnt > 3u) Y.d[(m_start + 3u) * pc.N + row] += a0.w * sc;
                    if (m_cnt > 4u) Y.d[(m_start + 4u) * pc.N + row] += a1.x * sc;
                    if (m_cnt > 5u) Y.d[(m_start + 5u) * pc.N + row] += a1.y * sc;
                    if (m_cnt > 6u) Y.d[(m_start + 6u) * pc.N + row] += a1.z * sc;
                    if (m_cnt > 7u) Y.d[(m_start + 7u) * pc.N + row] += a1.w * sc;
                } else {
                    Y.d[(m_start + 0u) * pc.N + row] = a0.x * sc;
                    if (m_cnt > 1u) Y.d[(m_start + 1u) * pc.N + row] = a0.y * sc;
                    if (m_cnt > 2u) Y.d[(m_start + 2u) * pc.N + row] = a0.z * sc;
                    if (m_cnt > 3u) Y.d[(m_start + 3u) * pc.N + row] = a0.w * sc;
                    if (m_cnt > 4u) Y.d[(m_start + 4u) * pc.N + row] = a1.x * sc;
                    if (m_cnt > 5u) Y.d[(m_start + 5u) * pc.N + row] = a1.y * sc;
                    if (m_cnt > 6u) Y.d[(m_start + 6u) * pc.N + row] = a1.z * sc;
                    if (m_cnt > 7u) Y.d[(m_start + 7u) * pc.N + row] = a1.w * sc;
                }
            }
            return;
        }

        float acc[16];
        for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0;
        for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
            vec4 wv = W4.d[w_row0 + i4];
            for (uint m = 0u; m < m_cnt; ++m) acc[m] += dot(wv, X4.d[xb + m * k4 + i4]);
        }
        for (uint m = 0u; m < m_cnt; ++m) acc[m] = subgroupAdd(acc[m]);
        if (subgroupElect()) {
            float sc = pc.scale;
            if (pc.accum != 0u) {
                for (uint m = 0u; m < m_cnt; ++m) Y.d[(m_start + m) * pc.N + row] += acc[m] * sc;
            } else {
                for (uint m = 0u; m < m_cnt; ++m) Y.d[(m_start + m) * pc.N + row] = acc[m] * sc;
            }
        }
        return;
    }

    uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.N) return;
    uint w_row0 = row * k4;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (uint i4 = lane; i4 < k4; i4 += sg_sz) {
        vec4 wv = W4.d[w_row0 + i4];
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
