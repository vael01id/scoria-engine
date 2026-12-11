#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Tiled M = 1..64 Q8_0 x Q8_1 GEMM for Prefill Phase A.
 * Supports both LL2 tensor-split 64B-aligned SOA (pc.pad != 0) and AoS (pc.pad == 0).
 * Uses pure scalar vec4 accumulators on m_cnt == 16 fast path (0 dynamic array indexing, 0 VGPR spill).
 * Bit-exact with matvec_q8_0.glsl.
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(local_size_x_id = 4) in;
layout(constant_id = 5) const uint TILE_M64      = 0u;
layout(constant_id = 6) const uint ROWS_PER_TILE = 1u;

int sc_dot_q8_uvec4(uvec4 q0, uvec4 q1, BlockQ8_1 xm) {
    return dotPacked4x8EXT(int(q0.x), int(xm.qs[0])) + dotPacked4x8EXT(int(q0.y), int(xm.qs[1]))
         + dotPacked4x8EXT(int(q0.z), int(xm.qs[2])) + dotPacked4x8EXT(int(q0.w), int(xm.qs[3]))
         + dotPacked4x8EXT(int(q1.x), int(xm.qs[4])) + dotPacked4x8EXT(int(q1.y), int(xm.qs[5]))
         + dotPacked4x8EXT(int(q1.z), int(xm.qs[6])) + dotPacked4x8EXT(int(q1.w), int(xm.qs[7]));
}

vec4 sg_add_vec4(vec4 v) {
    return vec4(subgroupAdd(v.x), subgroupAdd(v.y), subgroupAdd(v.z), subgroupAdd(v.w));
}

void store_vec4_rows(F32Buf Y, uint m0, uint N, uint row, vec4 v, float sc, uint accum) {
    if (accum != 0u) {
        Y.d[(m0 + 0u) * N + row] += v.x * sc;
        Y.d[(m0 + 1u) * N + row] += v.y * sc;
        Y.d[(m0 + 2u) * N + row] += v.z * sc;
        Y.d[(m0 + 3u) * N + row] += v.w * sc;
    } else {
        Y.d[(m0 + 0u) * N + row] = v.x * sc;
        Y.d[(m0 + 1u) * N + row] = v.y * sc;
        Y.d[(m0 + 2u) * N + row] = v.z * sc;
        Y.d[(m0 + 3u) * N + row] = v.w * sc;
    }
}

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ8_0 [N, K/32] (tensor-split SOA if pad != 0) */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..64 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void main() {
    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y = F32Buf(pc.y_bda);

    uint nb    = pc.K >> 5u;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;

    uint m_start = (TILE_M64 != 0u) ? (gl_SubgroupID * 16u) : 0u;
    if (m_start >= pc.M) return;
    uint m_cnt = min(pc.M - m_start, 16u);
    uint xb    = m_start * nb;

    if (TILE_M64 != 0u && ROWS_PER_TILE == 2u) {
        uint row0 = gl_WorkGroupID.x * 2u;
        if (row0 >= pc.N) return;
        bool has1 = (row0 + 1u) < pc.N;
        uint row1 = has1 ? (row0 + 1u) : row0;

        if (m_cnt == 16u) {
            vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
            vec4 b0 = vec4(0.0), b1 = vec4(0.0), b2 = vec4(0.0), b3 = vec4(0.0);

            if (pc.pad != 0u) {
                U32Vec4Buf WQS0 = U32Vec4Buf(pc.w_bda + uint64_t(row0) * uint64_t(nb) * 32ul);
                F16Buf     WD0  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row0) * uint64_t(nb)) * 2ul);
                U32Vec4Buf WQS1 = U32Vec4Buf(pc.w_bda + uint64_t(row1) * uint64_t(nb) * 32ul);
                F16Buf     WD1  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row1) * uint64_t(nb)) * 2ul);
                for (uint b = lane; b < nb; b += sg_sz) {
                    uvec4 q0_0 = WQS0.d[2u * b], q1_0 = WQS0.d[2u * b + 1u];
                    float dw0  = float(WD0.d[b]);
                    uvec4 q0_1 = WQS1.d[2u * b], q1_1 = WQS1.d[2u * b + 1u];
                    float dw1  = float(WD1.d[b]);
                    BlockQ8_1 xm; float xd;
                    #define Q8_STEP2(idx, av, bv) \
                        xm = X.b[xb + (idx) * nb + b]; xd = float(xm.d); \
                        av += dw0 * xd * float(sc_dot_q8_uvec4(q0_0, q1_0, xm)); \
                        bv += dw1 * xd * float(sc_dot_q8_uvec4(q0_1, q1_1, xm));
                    Q8_STEP2( 0u, a0.x, b0.x) Q8_STEP2( 1u, a0.y, b0.y) Q8_STEP2( 2u, a0.z, b0.z) Q8_STEP2( 3u, a0.w, b0.w)
                    Q8_STEP2( 4u, a1.x, b1.x) Q8_STEP2( 5u, a1.y, b1.y) Q8_STEP2( 6u, a1.z, b1.z) Q8_STEP2( 7u, a1.w, b1.w)
                    Q8_STEP2( 8u, a2.x, b2.x) Q8_STEP2( 9u, a2.y, b2.y) Q8_STEP2(10u, a2.z, b2.z) Q8_STEP2(11u, a2.w, b2.w)
                    Q8_STEP2(12u, a3.x, b3.x) Q8_STEP2(13u, a3.y, b3.y) Q8_STEP2(14u, a3.z, b3.z) Q8_STEP2(15u, a3.w, b3.w)
                    #undef Q8_STEP2
                }
            } else {
                BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
                uint wb0 = row0 * nb, wb1 = row1 * nb;
                for (uint b = lane; b < nb; b += sg_sz) {
                    BlockQ8_0 w0 = W.b[wb0 + b];
                    BlockQ8_0 w1 = W.b[wb1 + b];
                    BlockQ8_1 xm;
                    #define Q8_AOS2(idx, av, bv) \
                        xm = X.b[xb + (idx) * nb + b]; \
                        av += sc_dot_q8_0_q8_1(w0, xm); \
                        bv += sc_dot_q8_0_q8_1(w1, xm);
                    Q8_AOS2( 0u, a0.x, b0.x) Q8_AOS2( 1u, a0.y, b0.y) Q8_AOS2( 2u, a0.z, b0.z) Q8_AOS2( 3u, a0.w, b0.w)
                    Q8_AOS2( 4u, a1.x, b1.x) Q8_AOS2( 5u, a1.y, b1.y) Q8_AOS2( 6u, a1.z, b1.z) Q8_AOS2( 7u, a1.w, b1.w)
                    Q8_AOS2( 8u, a2.x, b2.x) Q8_AOS2( 9u, a2.y, b2.y) Q8_AOS2(10u, a2.z, b2.z) Q8_AOS2(11u, a2.w, b2.w)
                    Q8_AOS2(12u, a3.x, b3.x) Q8_AOS2(13u, a3.y, b3.y) Q8_AOS2(14u, a3.z, b3.z) Q8_AOS2(15u, a3.w, b3.w)
                    #undef Q8_AOS2
                }
            }

            a0 = sg_add_vec4(a0); a1 = sg_add_vec4(a1); a2 = sg_add_vec4(a2); a3 = sg_add_vec4(a3);
            b0 = sg_add_vec4(b0); b1 = sg_add_vec4(b1); b2 = sg_add_vec4(b2); b3 = sg_add_vec4(b3);
            if (subgroupElect()) {
                store_vec4_rows(Y, m_start +  0u, pc.N, row0, a0, pc.scale, pc.accum);
                store_vec4_rows(Y, m_start +  4u, pc.N, row0, a1, pc.scale, pc.accum);
                store_vec4_rows(Y, m_start +  8u, pc.N, row0, a2, pc.scale, pc.accum);
                store_vec4_rows(Y, m_start + 12u, pc.N, row0, a3, pc.scale, pc.accum);
                if (has1) {
                    store_vec4_rows(Y, m_start +  0u, pc.N, row1, b0, pc.scale, pc.accum);
                    store_vec4_rows(Y, m_start +  4u, pc.N, row1, b1, pc.scale, pc.accum);
                    store_vec4_rows(Y, m_start +  8u, pc.N, row1, b2, pc.scale, pc.accum);
                    store_vec4_rows(Y, m_start + 12u, pc.N, row1, b3, pc.scale, pc.accum);
                }
            }
            return;
        }

        float acc0[16], acc1[16];
        for (uint m = 0u; m < 16u; ++m) { acc0[m] = 0.0; acc1[m] = 0.0; }
        if (pc.pad != 0u) {
            U32Vec4Buf WQS0 = U32Vec4Buf(pc.w_bda + uint64_t(row0) * uint64_t(nb) * 32ul);
            F16Buf     WD0  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row0) * uint64_t(nb)) * 2ul);
            U32Vec4Buf WQS1 = U32Vec4Buf(pc.w_bda + uint64_t(row1) * uint64_t(nb) * 32ul);
            F16Buf     WD1  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row1) * uint64_t(nb)) * 2ul);
            for (uint b = lane; b < nb; b += sg_sz) {
                uvec4 q0_0 = WQS0.d[2u * b], q1_0 = WQS0.d[2u * b + 1u]; float dw0 = float(WD0.d[b]);
                uvec4 q0_1 = WQS1.d[2u * b], q1_1 = WQS1.d[2u * b + 1u]; float dw1 = float(WD1.d[b]);
                for (uint m = 0u; m < m_cnt; ++m) {
                    BlockQ8_1 xm = X.b[xb + m * nb + b]; float xd = float(xm.d);
                    acc0[m] += dw0 * xd * float(sc_dot_q8_uvec4(q0_0, q1_0, xm));
                    acc1[m] += dw1 * xd * float(sc_dot_q8_uvec4(q0_1, q1_1, xm));
                }
            }
        } else {
            BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
            uint wb0 = row0 * nb, wb1 = row1 * nb;
            for (uint b = lane; b < nb; b += sg_sz) {
                BlockQ8_0 w0 = W.b[wb0 + b], w1 = W.b[wb1 + b];
                for (uint m = 0u; m < m_cnt; ++m) {
                    BlockQ8_1 xm = X.b[xb + m * nb + b];
                    acc0[m] += sc_dot_q8_0_q8_1(w0, xm);
                    acc1[m] += sc_dot_q8_0_q8_1(w1, xm);
                }
            }
        }
        for (uint m = 0u; m < m_cnt; ++m) { acc0[m] = subgroupAdd(acc0[m]); acc1[m] = subgroupAdd(acc1[m]); }
        if (subgroupElect()) {
            float sc = pc.scale;
            if (pc.accum != 0u) {
                for (uint m = 0u; m < m_cnt; ++m) {
                    uint yb = (m_start + m) * pc.N;
                    Y.d[yb + row0] += acc0[m] * sc;
                    if (has1) Y.d[yb + row1] += acc1[m] * sc;
                }
            } else {
                for (uint m = 0u; m < m_cnt; ++m) {
                    uint yb = (m_start + m) * pc.N;
                    Y.d[yb + row0] = acc0[m] * sc;
                    if (has1) Y.d[yb + row1] = acc1[m] * sc;
                }
            }
        }
        return;
    }

    uint row = (TILE_M64 != 0u)
             ? gl_WorkGroupID.x
             : (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID);
    if (row >= pc.N) return;

    if (m_cnt == 16u) {
        vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
        if (pc.pad != 0u) {
            U32Vec4Buf WQS = U32Vec4Buf(pc.w_bda + uint64_t(row) * uint64_t(nb) * 32ul);
            F16Buf     WD  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row) * uint64_t(nb)) * 2ul);
            for (uint b = lane; b < nb; b += sg_sz) {
                uvec4 q0 = WQS.d[2u * b], q1 = WQS.d[2u * b + 1u];
                float dw = float(WD.d[b]);
                BlockQ8_1 xm;
                #define Q8_STEP1(idx, av) \
                    xm = X.b[xb + (idx) * nb + b]; \
                    av += dw * float(xm.d) * float(sc_dot_q8_uvec4(q0, q1, xm));
                Q8_STEP1( 0u, a0.x) Q8_STEP1( 1u, a0.y) Q8_STEP1( 2u, a0.z) Q8_STEP1( 3u, a0.w)
                Q8_STEP1( 4u, a1.x) Q8_STEP1( 5u, a1.y) Q8_STEP1( 6u, a1.z) Q8_STEP1( 7u, a1.w)
                Q8_STEP1( 8u, a2.x) Q8_STEP1( 9u, a2.y) Q8_STEP1(10u, a2.z) Q8_STEP1(11u, a2.w)
                Q8_STEP1(12u, a3.x) Q8_STEP1(13u, a3.y) Q8_STEP1(14u, a3.z) Q8_STEP1(15u, a3.w)
                #undef Q8_STEP1
            }
        } else {
            BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
            uint wb = row * nb;
            for (uint b = lane; b < nb; b += sg_sz) {
                BlockQ8_0 w = W.b[wb + b];
                #define Q8_AOS1(idx, av) av += sc_dot_q8_0_q8_1(w, X.b[xb + (idx) * nb + b]);
                Q8_AOS1( 0u, a0.x) Q8_AOS1( 1u, a0.y) Q8_AOS1( 2u, a0.z) Q8_AOS1( 3u, a0.w)
                Q8_AOS1( 4u, a1.x) Q8_AOS1( 5u, a1.y) Q8_AOS1( 6u, a1.z) Q8_AOS1( 7u, a1.w)
                Q8_AOS1( 8u, a2.x) Q8_AOS1( 9u, a2.y) Q8_AOS1(10u, a2.z) Q8_AOS1(11u, a2.w)
                Q8_AOS1(12u, a3.x) Q8_AOS1(13u, a3.y) Q8_AOS1(14u, a3.z) Q8_AOS1(15u, a3.w)
                #undef Q8_AOS1
            }
        }
        a0 = sg_add_vec4(a0); a1 = sg_add_vec4(a1); a2 = sg_add_vec4(a2); a3 = sg_add_vec4(a3);
        if (subgroupElect()) {
            store_vec4_rows(Y, m_start +  0u, pc.N, row, a0, pc.scale, pc.accum);
            store_vec4_rows(Y, m_start +  4u, pc.N, row, a1, pc.scale, pc.accum);
            store_vec4_rows(Y, m_start +  8u, pc.N, row, a2, pc.scale, pc.accum);
            store_vec4_rows(Y, m_start + 12u, pc.N, row, a3, pc.scale, pc.accum);
        }
        return;
    }

    float acc[16];
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0;
    if (pc.pad != 0u) {
        U32Vec4Buf WQS = U32Vec4Buf(pc.w_bda + uint64_t(row) * uint64_t(nb) * 32ul);
        F16Buf     WD  = F16Buf(pc.w_bda + (uint64_t(pc.pad) * uint64_t(nb) + uint64_t(row) * uint64_t(nb)) * 2ul);
        for (uint b = lane; b < nb; b += sg_sz) {
            uvec4 q0 = WQS.d[2u * b], q1 = WQS.d[2u * b + 1u];
            float dw = float(WD.d[b]);
            for (uint m = 0u; m < m_cnt; ++m) {
                BlockQ8_1 xm = X.b[xb + m * nb + b];
                acc[m] += dw * float(xm.d) * float(sc_dot_q8_uvec4(q0, q1, xm));
            }
        }
    } else {
        BlockQ8_0Buf W = BlockQ8_0Buf(pc.w_bda);
        uint w_base = row * nb;
        for (uint b = lane; b < nb; b += sg_sz) {
            BlockQ8_0 w = W.b[w_base + b];
            for (uint m = 0u; m < m_cnt; ++m) {
                acc[m] += sc_dot_q8_0_q8_1(w, X.b[xb + m * nb + b]);
            }
        }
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
}
