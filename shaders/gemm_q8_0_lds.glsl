#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* K-Tiled 2-Row/Wave LDS-Streaming Q8_0 x Q8_1 GEMM for Prefill Phase A (P3-5).
 * Requires Wave64 (sg_sz == 64), K multiple of 2048 (nb multiple of 64), 16B-aligned x_bda.
 * 4 Wave64s/WG x 2 rows/wave = 8 rows/WG (33 WGs for N=260 hc_down_inj -> balanced across 12 CUs!).
 * Streams 8 tokens x 64 blocks coalesced (uvec4) into 18.0 KiB LDS (3 WGs/CU, 0 bank conflicts!).
 * Bit-exact (0.0000e+00) with matvec_q8_0.glsl (Wave64).
 * Dispatch: gx = ceil(N / 8), gy = 1, gz = 1. Wave64 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ8_0 [N, K/32] (tensor-split SOA if pad != 0) */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] (16B-aligned) */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;     /* multiple of 2048 */
    uint     M;     /* 1..64 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

/* 8 tokens x 64 blocks x 9 uints = 4608 uints = 18.0 KiB LDS (3 WGs/CU, 0 bank conflicts!) */
shared uint s_x[4608];

int dot_q8_lds(uvec4 q0, uvec4 q1, int x0, int x1, int x2, int x3, int x4, int x5, int x6, int x7) {
    return dotPacked4x8EXT(int(q0.x), x0) + dotPacked4x8EXT(int(q0.y), x1)
         + dotPacked4x8EXT(int(q0.z), x2) + dotPacked4x8EXT(int(q0.w), x3)
         + dotPacked4x8EXT(int(q1.x), x4) + dotPacked4x8EXT(int(q1.y), x5)
         + dotPacked4x8EXT(int(q1.z), x6) + dotPacked4x8EXT(int(q1.w), x7);
}

void load_q8_blk(
    uint64_t w_bda, uint pad, uint nb, uint row, uint b,
    out uvec4 q0, out uvec4 q1, out float dw
) {
    if (pad != 0u) {
        U32Vec4Buf WQS = U32Vec4Buf(w_bda + uint64_t(row) * uint64_t(nb) * 32ul);
        F16Buf     WD  = F16Buf(w_bda + (uint64_t(pad) * uint64_t(nb) + uint64_t(row) * uint64_t(nb)) * 2ul);
        q0 = WQS.d[2u * b];
        q1 = WQS.d[2u * b + 1u];
        dw = float(WD.d[b]);
    } else {
        BlockQ8_0 w = BlockQ8_0Buf(w_bda).b[row * nb + b];
        dw = float(w.d);
        q0 = uvec4(
            uint(w.qs[ 0]) | (uint(w.qs[ 1]) << 16u),
            uint(w.qs[ 2]) | (uint(w.qs[ 3]) << 16u),
            uint(w.qs[ 4]) | (uint(w.qs[ 5]) << 16u),
            uint(w.qs[ 6]) | (uint(w.qs[ 7]) << 16u)
        );
        q1 = uvec4(
            uint(w.qs[ 8]) | (uint(w.qs[ 9]) << 16u),
            uint(w.qs[10]) | (uint(w.qs[11]) << 16u),
            uint(w.qs[12]) | (uint(w.qs[13]) << 16u),
            uint(w.qs[14]) | (uint(w.qs[15]) << 16u)
        );
    }
}

void store_row_t4(F32Buf Y, uint m0, uint N, uint row, vec4 v, float sc, uint accum) {
    if (accum != 0u) {
        Y.d[(m0 + 0u) * N + row] += v.x * sc; Y.d[(m0 + 1u) * N + row] += v.y * sc;
        Y.d[(m0 + 2u) * N + row] += v.z * sc; Y.d[(m0 + 3u) * N + row] += v.w * sc;
    } else {
        Y.d[(m0 + 0u) * N + row] = v.x * sc; Y.d[(m0 + 1u) * N + row] = v.y * sc;
        Y.d[(m0 + 2u) * N + row] = v.z * sc; Y.d[(m0 + 3u) * N + row] = v.w * sc;
    }
}

vec4 sg_add_v4(vec4 v) {
    return vec4(subgroupAdd(v.x), subgroupAdd(v.y), subgroupAdd(v.z), subgroupAdd(v.w));
}

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;          /* 0..3 */
    uint lane = gl_SubgroupInvocationID; /* 0..63 */
    uint nb   = pc.K >> 5u;              /* multiple of 64 */

    uint row0 = gl_WorkGroupID.x * 8u + sg * 2u;
    bool has0 = row0 < pc.N;
    bool has1 = (row0 + 1u) < pc.N;
    uint r0   = has0 ? row0 : 0u;
    uint r1   = has1 ? (row0 + 1u) : r0;

    U32Vec4Buf X4 = U32Vec4Buf(pc.x_bda);
    F32Buf     Y  = F32Buf(pc.y_bda);
    uint blk_u    = lane * 9u;
    float sc      = pc.scale;

    uint m_base = gl_WorkGroupID.y * 32u;
    uint m_end  = min(m_base + 32u, pc.M);
    if (m_base >= m_end) return;

    if (nb == 64u) {
        uvec4 q0_0 = uvec4(0u), q1_0 = uvec4(0u), q0_1 = uvec4(0u), q1_1 = uvec4(0u);
        float dw0 = 0.0, dw1 = 0.0;
        if (has0) {
            load_q8_blk(pc.w_bda, pc.pad, nb, r0, lane, q0_0, q1_0, dw0);
            if (has1) load_q8_blk(pc.w_bda, pc.pad, nb, r1, lane, q0_1, q1_1, dw1);
        }

        for (uint m0 = m_base; m0 < m_end; m0 += 8u) {
            uint m_cnt = min(8u, m_end - m0);
            uint n_v4  = m_cnt * 144u;
            for (uint i = tid; i < n_v4; i += 256u) {
                uint tm     = i / 144u;
                uint j4     = i - tm * 144u;
                uint x4_idx = (((m0 + tm) * nb) * 9u) >> 2u;
                uvec4 v     = X4.d[x4_idx + j4];
                uint dst    = tm * 576u + (j4 << 2u);
                s_x[dst + 0u] = v.x; s_x[dst + 1u] = v.y; s_x[dst + 2u] = v.z; s_x[dst + 3u] = v.w;
            }
            barrier();

            if (has0) {
                if (m_cnt == 8u) {
                    vec4 a0_0 = vec4(0.0), a1_0 = vec4(0.0);
                    vec4 a0_1 = vec4(0.0), a1_1 = vec4(0.0);
                    #define Q8_LDS_STEP(tm, c0, c1) { \
                        uint off = (tm) * 576u + blk_u; \
                        float xd = unpackHalf2x16(s_x[off]).x; \
                        int x0 = int(s_x[off + 1u]), x1 = int(s_x[off + 2u]), x2 = int(s_x[off + 3u]), x3 = int(s_x[off + 4u]); \
                        int x4 = int(s_x[off + 5u]), x5 = int(s_x[off + 6u]), x6 = int(s_x[off + 7u]), x7 = int(s_x[off + 8u]); \
                        c0 = dw0 * xd * float(dot_q8_lds(q0_0, q1_0, x0, x1, x2, x3, x4, x5, x6, x7)); \
                        c1 = dw1 * xd * float(dot_q8_lds(q0_1, q1_1, x0, x1, x2, x3, x4, x5, x6, x7)); \
                    }
                    Q8_LDS_STEP(0u, a0_0.x, a0_1.x) Q8_LDS_STEP(1u, a0_0.y, a0_1.y)
                    Q8_LDS_STEP(2u, a0_0.z, a0_1.z) Q8_LDS_STEP(3u, a0_0.w, a0_1.w)
                    Q8_LDS_STEP(4u, a1_0.x, a1_1.x) Q8_LDS_STEP(5u, a1_0.y, a1_1.y)
                    Q8_LDS_STEP(6u, a1_0.z, a1_1.z) Q8_LDS_STEP(7u, a1_0.w, a1_1.w)
                    #undef Q8_LDS_STEP
                    a0_0 = sg_add_v4(a0_0); a1_0 = sg_add_v4(a1_0);
                    a0_1 = sg_add_v4(a0_1); a1_1 = sg_add_v4(a1_1);
                    if (subgroupElect()) {
                        store_row_t4(Y, m0 + 0u, pc.N, row0, a0_0, sc, pc.accum);
                        store_row_t4(Y, m0 + 4u, pc.N, row0, a1_0, sc, pc.accum);
                        if (has1) {
                            store_row_t4(Y, m0 + 0u, pc.N, row0 + 1u, a0_1, sc, pc.accum);
                            store_row_t4(Y, m0 + 4u, pc.N, row0 + 1u, a1_1, sc, pc.accum);
                        }
                    }
                } else {
                    for (uint tm = 0u; tm < m_cnt; ++tm) {
                        uint off = tm * 576u + blk_u;
                        float xd = unpackHalf2x16(s_x[off]).x;
                        int x0 = int(s_x[off + 1u]), x1 = int(s_x[off + 2u]), x2 = int(s_x[off + 3u]), x3 = int(s_x[off + 4u]);
                        int x4 = int(s_x[off + 5u]), x5 = int(s_x[off + 6u]), x6 = int(s_x[off + 7u]), x7 = int(s_x[off + 8u]);
                        float s0 = subgroupAdd(dw0 * xd * float(dot_q8_lds(q0_0, q1_0, x0, x1, x2, x3, x4, x5, x6, x7)));
                        float s1 = subgroupAdd(dw1 * xd * float(dot_q8_lds(q0_1, q1_1, x0, x1, x2, x3, x4, x5, x6, x7)));
                        if (subgroupElect()) {
                            uint yb = (m0 + tm) * pc.N;
                            if (pc.accum != 0u) {
                                Y.d[yb + row0] += s0 * sc;
                                if (has1) Y.d[yb + row0 + 1u] += s1 * sc;
                            } else {
                                Y.d[yb + row0] = s0 * sc;
                                if (has1) Y.d[yb + row0 + 1u] = s1 * sc;
                            }
                        }
                    }
                }
            }
            if (m0 + 8u < m_end) barrier();
        }
        return;
    }

    for (uint m0 = m_base; m0 < m_end; m0 += 8u) {
        uint m_cnt = min(8u, m_end - m0);
        uint n_v4  = m_cnt * 144u;

        if (m_cnt == 8u) {
            vec4 a0_0 = vec4(0.0), a1_0 = vec4(0.0);
            vec4 a0_1 = vec4(0.0), a1_1 = vec4(0.0);

            for (uint b0 = 0u; b0 < nb; b0 += 64u) {
                for (uint i = tid; i < n_v4; i += 256u) {
                    uint tm     = i / 144u;
                    uint j4     = i - tm * 144u;
                    uint x4_idx = (((m0 + tm) * nb + b0) * 9u) >> 2u;
                    uvec4 v     = X4.d[x4_idx + j4];
                    uint dst    = tm * 576u + (j4 << 2u);
                    s_x[dst + 0u] = v.x; s_x[dst + 1u] = v.y; s_x[dst + 2u] = v.z; s_x[dst + 3u] = v.w;
                }
                barrier();

                if (has0) {
                    uint b = b0 + lane;
                    uvec4 q0_0, q1_0, q0_1, q1_1;
                    float dw0, dw1;
                    load_q8_blk(pc.w_bda, pc.pad, nb, r0, b, q0_0, q1_0, dw0);
                    load_q8_blk(pc.w_bda, pc.pad, nb, r1, b, q0_1, q1_1, dw1);

                    #define Q8_LDS_STEP(tm, c0, c1) { \
                        uint off = (tm) * 576u + blk_u; \
                        float xd = unpackHalf2x16(s_x[off]).x; \
                        int x0 = int(s_x[off + 1u]), x1 = int(s_x[off + 2u]), x2 = int(s_x[off + 3u]), x3 = int(s_x[off + 4u]); \
                        int x4 = int(s_x[off + 5u]), x5 = int(s_x[off + 6u]), x6 = int(s_x[off + 7u]), x7 = int(s_x[off + 8u]); \
                        c0 += dw0 * xd * float(dot_q8_lds(q0_0, q1_0, x0, x1, x2, x3, x4, x5, x6, x7)); \
                        c1 += dw1 * xd * float(dot_q8_lds(q0_1, q1_1, x0, x1, x2, x3, x4, x5, x6, x7)); \
                    }
                    Q8_LDS_STEP(0u, a0_0.x, a0_1.x) Q8_LDS_STEP(1u, a0_0.y, a0_1.y)
                    Q8_LDS_STEP(2u, a0_0.z, a0_1.z) Q8_LDS_STEP(3u, a0_0.w, a0_1.w)
                    Q8_LDS_STEP(4u, a1_0.x, a1_1.x) Q8_LDS_STEP(5u, a1_0.y, a1_1.y)
                    Q8_LDS_STEP(6u, a1_0.z, a1_1.z) Q8_LDS_STEP(7u, a1_0.w, a1_1.w)
                    #undef Q8_LDS_STEP
                }
                if (b0 + 64u < nb || m0 + 8u < m_end) barrier();
            }

            if (has0) {
                a0_0 = sg_add_v4(a0_0); a1_0 = sg_add_v4(a1_0);
                a0_1 = sg_add_v4(a0_1); a1_1 = sg_add_v4(a1_1);
                if (subgroupElect()) {
                    store_row_t4(Y, m0 + 0u, pc.N, row0, a0_0, sc, pc.accum);
                    store_row_t4(Y, m0 + 4u, pc.N, row0, a1_0, sc, pc.accum);
                    if (has1) {
                        store_row_t4(Y, m0 + 0u, pc.N, row0 + 1u, a0_1, sc, pc.accum);
                        store_row_t4(Y, m0 + 4u, pc.N, row0 + 1u, a1_1, sc, pc.accum);
                    }
                }
            }
        } else {
            float acc0[8], acc1[8];
            for (uint tm = 0u; tm < 8u; ++tm) { acc0[tm] = 0.0; acc1[tm] = 0.0; }

            for (uint b0 = 0u; b0 < nb; b0 += 64u) {
                for (uint i = tid; i < n_v4; i += 256u) {
                    uint tm     = i / 144u;
                    uint j4     = i - tm * 144u;
                    uint x4_idx = (((m0 + tm) * nb + b0) * 9u) >> 2u;
                    uvec4 v     = X4.d[x4_idx + j4];
                    uint dst    = tm * 576u + (j4 << 2u);
                    s_x[dst + 0u] = v.x; s_x[dst + 1u] = v.y; s_x[dst + 2u] = v.z; s_x[dst + 3u] = v.w;
                }
                barrier();

                if (has0) {
                    uint b = b0 + lane;
                    uvec4 q0_0, q1_0, q0_1, q1_1;
                    float dw0, dw1;
                    load_q8_blk(pc.w_bda, pc.pad, nb, r0, b, q0_0, q1_0, dw0);
                    load_q8_blk(pc.w_bda, pc.pad, nb, r1, b, q0_1, q1_1, dw1);
                    for (uint tm = 0u; tm < m_cnt; ++tm) {
                        uint off = tm * 576u + blk_u;
                        float xd = unpackHalf2x16(s_x[off]).x;
                        int x0 = int(s_x[off + 1u]), x1 = int(s_x[off + 2u]), x2 = int(s_x[off + 3u]), x3 = int(s_x[off + 4u]);
                        int x4 = int(s_x[off + 5u]), x5 = int(s_x[off + 6u]), x6 = int(s_x[off + 7u]), x7 = int(s_x[off + 8u]);
                        acc0[tm] += dw0 * xd * float(dot_q8_lds(q0_0, q1_0, x0, x1, x2, x3, x4, x5, x6, x7));
                        acc1[tm] += dw1 * xd * float(dot_q8_lds(q0_1, q1_1, x0, x1, x2, x3, x4, x5, x6, x7));
                    }
                }
                if (b0 + 64u < nb) barrier();
            }

            if (has0) {
                for (uint tm = 0u; tm < m_cnt; ++tm) {
                    float s0 = subgroupAdd(acc0[tm]);
                    float s1 = subgroupAdd(acc1[tm]);
                    if (subgroupElect()) {
                        uint yb = (m0 + tm) * pc.N;
                        if (pc.accum != 0u) {
                            Y.d[yb + row0] += s0 * sc;
                            if (has1) Y.d[yb + row0 + 1u] += s1 * sc;
                        } else {
                            Y.d[yb + row0] = s0 * sc;
                            if (has1) Y.d[yb + row0 + 1u] = s1 * sc;
                        }
                    }
                }
            }
        }
    }
}
