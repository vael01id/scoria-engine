#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Tiled M = 1..64 Q4_K x Q8_1 GEMM for Prefill Phase A.
 *   TILE_M64 == 0 (M = 1..16): 1 subgroup per output row (gx = ceil(N / gl_NumSubgroups)).
 *   TILE_M64 == 1 (M = 17..64): 4 subgroups share ROWS_PER_TILE (1 or 2) rows via L0/L1;
 *     subgroup s computes tokens [s*16 .. min(M, s*16+16)), gx = ceil(N / ROWS_PER_TILE).
 *     Use local_size_x = 128 (4 Wave32) or 256 (4 Wave64 via local_size_x_id = 4).
 * Uses pure scalar vec4 accumulators on the m_cnt == 16 fast path (0 dynamic array indexing, 0 VGPR spill).
 * Bit-exact with matvec_q4_k.glsl.
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(local_size_x_id = 4) in;
layout(constant_id = 3) const uint SOA_Q4K       = 0u;
layout(constant_id = 5) const uint TILE_M64      = 0u;
layout(constant_id = 6) const uint ROWS_PER_TILE = 1u;

int sc_dot_u4_q8(uvec4 r0, uvec4 r1, BlockQ8_1 x) {
    return dotPacked4x8EXT(int(r0.x), int(x.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x.qs[1]))
         + dotPacked4x8EXT(int(r0.z), int(x.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x.qs[3]))
         + dotPacked4x8EXT(int(r1.x), int(x.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x.qs[5]))
         + dotPacked4x8EXT(int(r1.z), int(x.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x.qs[7]));
}

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ4_K [N, K/256] */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..64 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void load_q4k_pair(
    BlockQ4_KBuf W, U32Vec4Buf W4, BlockQ4_KHdrBuf WH,
    uint blk, uint is0, uint is1,
    out float ds0, out float ms0, out float ds1, out float ms1,
    out uvec4 lo0, out uvec4 lo1, out uvec4 hi0, out uvec4 hi1
) {
    float dw, dmin;
    uint sc0, mn0, sc1, mn1;
    uint q4_idx;
    if (SOA_Q4K != 0u) {
        BlockQ4_KHdr h = WH.b[blk];
        dw   = float(h.d);
        dmin = float(h.dmin);
        sc_get_scale_min_k4(is0, h.scales, sc0, mn0);
        sc_get_scale_min_k4(is1, h.scales, sc1, mn1);
        q4_idx = blk * 8u + is0;
    } else {
        dw   = float(W.b[blk].d);
        dmin = float(W.b[blk].dmin);
        sc_get_scale_min_k4(is0, W.b[blk].scales, sc0, mn0);
        sc_get_scale_min_k4(is1, W.b[blk].scales, sc1, mn1);
        q4_idx = blk * 9u + 1u + is0;
    }
    ds0 = dw * float(sc0); ms0 = dmin * float(mn0);
    ds1 = dw * float(sc1); ms1 = dmin * float(mn1);
    uvec4 raw0 = W4.d[q4_idx];
    uvec4 raw1 = W4.d[q4_idx + 1u];
    lo0 = raw0 & uvec4(0x0F0F0F0Fu);
    lo1 = raw1 & uvec4(0x0F0F0F0Fu);
    hi0 = (raw0 >> 4u) & uvec4(0x0F0F0F0Fu);
    hi1 = (raw1 >> 4u) & uvec4(0x0F0F0F0Fu);
}

float dot_tok1(
    BlockQ8_1Buf X, uint base, uint sb0, uint sb1,
    float ds0, float ms0, float ds1, float ms1,
    uvec4 lo0, uvec4 lo1, uvec4 hi0, uvec4 hi1
) {
    BlockQ8_1 xl = X.b[base + sb0];
    BlockQ8_1 xh = X.b[base + sb1];
    return (ds0 * float(xl.d) * float(sc_dot_u4_q8(lo0, lo1, xl)) - ms0 * float(xl.s))
         + (ds1 * float(xh.d) * float(sc_dot_u4_q8(hi0, hi1, xh)) - ms1 * float(xh.s));
}

vec2 dot_tok2(
    BlockQ8_1Buf X, uint base, uint sb0, uint sb1,
    float ds0_0, float ms0_0, float ds1_0, float ms1_0,
    uvec4 lo0_0, uvec4 lo1_0, uvec4 hi0_0, uvec4 hi1_0,
    float ds0_1, float ms0_1, float ds1_1, float ms1_1,
    uvec4 lo0_1, uvec4 lo1_1, uvec4 hi0_1, uvec4 hi1_1
) {
    BlockQ8_1 xl = X.b[base + sb0];
    float xld = float(xl.d), xls = float(xl.s);
    float t0l = ds0_0 * xld * float(sc_dot_u4_q8(lo0_0, lo1_0, xl)) - ms0_0 * xls;
    float t1l = ds0_1 * xld * float(sc_dot_u4_q8(lo0_1, lo1_1, xl)) - ms0_1 * xls;
    BlockQ8_1 xh = X.b[base + sb1];
    float xhd = float(xh.d), xhs = float(xh.s);
    return vec2(
        t0l + (ds1_0 * xhd * float(sc_dot_u4_q8(hi0_0, hi1_0, xh)) - ms1_0 * xhs),
        t1l + (ds1_1 * xhd * float(sc_dot_u4_q8(hi0_1, hi1_1, xh)) - ms1_1 * xhs)
    );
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

vec4 sg_add_vec4(vec4 v) {
    return vec4(subgroupAdd(v.x), subgroupAdd(v.y), subgroupAdd(v.z), subgroupAdd(v.w));
}

void main() {
    BlockQ4_KBuf    W  = BlockQ4_KBuf(pc.w_bda);
    U32Vec4Buf      W4 = U32Vec4Buf(pc.w_bda);
    BlockQ8_1Buf    X  = BlockQ8_1Buf(pc.x_bda);
    F32Buf          Y  = F32Buf(pc.y_bda);

    uint n_sb    = pc.K >> 5u;
    uint n_blk   = pc.K >> 8u;
    BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(pc.w_bda + uint64_t(pc.pad) * uint64_t(n_blk) * 16ul);
    uint lane    = gl_SubgroupInvocationID;
    uint sg_sz   = gl_SubgroupSize;
    uint n_pairs = n_sb >> 1u;

    uint m_start = (TILE_M64 != 0u) ? (gl_SubgroupID * 16u) : 0u;
    if (m_start >= pc.M) return;
    uint m_cnt = min(pc.M - m_start, 16u);
    uint xb    = m_start * n_sb;

    if (TILE_M64 != 0u && ROWS_PER_TILE == 2u) {
        uint row0 = gl_WorkGroupID.x * 2u;
        if (row0 >= pc.N) return;
        bool has1 = (row0 + 1u) < pc.N;
        uint row1 = has1 ? (row0 + 1u) : row0;
        uint w_r0 = row0 * n_blk;
        uint w_r1 = row1 * n_blk;

        if (m_cnt == 16u) {
            vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
            vec4 b0 = vec4(0.0), b1 = vec4(0.0), b2 = vec4(0.0), b3 = vec4(0.0);

            for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
                uint blk_off = pair >> 2u;
                uint is0 = (pair & 3u) << 1u;
                uint is1 = is0 | 1u;
                uint sb0 = pair << 1u;
                uint sb1 = sb0 | 1u;

                float ds0_0, ms0_0, ds1_0, ms1_0;
                uvec4 lo0_0, lo1_0, hi0_0, hi1_0;
                load_q4k_pair(W, W4, WH, w_r0 + blk_off, is0, is1,
                              ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0);

                float ds0_1, ms0_1, ds1_1, ms1_1;
                uvec4 lo0_1, lo1_1, hi0_1, hi1_1;
                load_q4k_pair(W, W4, WH, w_r1 + blk_off, is0, is1,
                              ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1);

                vec2 t;
                t = dot_tok2(X, xb +  0u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a0.x += t.x; b0.x += t.y;
                t = dot_tok2(X, xb +  1u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a0.y += t.x; b0.y += t.y;
                t = dot_tok2(X, xb +  2u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a0.z += t.x; b0.z += t.y;
                t = dot_tok2(X, xb +  3u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a0.w += t.x; b0.w += t.y;
                t = dot_tok2(X, xb +  4u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a1.x += t.x; b1.x += t.y;
                t = dot_tok2(X, xb +  5u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a1.y += t.x; b1.y += t.y;
                t = dot_tok2(X, xb +  6u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a1.z += t.x; b1.z += t.y;
                t = dot_tok2(X, xb +  7u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a1.w += t.x; b1.w += t.y;
                t = dot_tok2(X, xb +  8u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a2.x += t.x; b2.x += t.y;
                t = dot_tok2(X, xb +  9u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a2.y += t.x; b2.y += t.y;
                t = dot_tok2(X, xb + 10u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a2.z += t.x; b2.z += t.y;
                t = dot_tok2(X, xb + 11u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a2.w += t.x; b2.w += t.y;
                t = dot_tok2(X, xb + 12u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a3.x += t.x; b3.x += t.y;
                t = dot_tok2(X, xb + 13u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a3.y += t.x; b3.y += t.y;
                t = dot_tok2(X, xb + 14u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a3.z += t.x; b3.z += t.y;
                t = dot_tok2(X, xb + 15u * n_sb, sb0, sb1, ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0, ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1); a3.w += t.x; b3.w += t.y;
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

        float acc0[16];
        float acc1[16];
        for (uint m = 0u; m < 16u; ++m) { acc0[m] = 0.0; acc1[m] = 0.0; }

        for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
            uint blk_off = pair >> 2u;
            uint is0 = (pair & 3u) << 1u;
            uint is1 = is0 | 1u;
            uint sb0 = pair << 1u;
            uint sb1 = sb0 | 1u;

            float ds0_0, ms0_0, ds1_0, ms1_0;
            uvec4 lo0_0, lo1_0, hi0_0, hi1_0;
            load_q4k_pair(W, W4, WH, w_r0 + blk_off, is0, is1,
                          ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0);

            float ds0_1, ms0_1, ds1_1, ms1_1;
            uvec4 lo0_1, lo1_1, hi0_1, hi1_1;
            load_q4k_pair(W, W4, WH, w_r1 + blk_off, is0, is1,
                          ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1);

            for (uint m = 0u; m < m_cnt; ++m) {
                vec2 t = dot_tok2(X, xb + m * n_sb, sb0, sb1,
                                  ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0,
                                  ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1);
                acc0[m] += t.x;
                acc1[m] += t.y;
            }
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            acc0[m] = subgroupAdd(acc0[m]);
            acc1[m] = subgroupAdd(acc1[m]);
        }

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
    uint w_row0 = row * n_blk;

    if (m_cnt == 16u) {
        vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);

        for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
            uint blk = w_row0 + (pair >> 2u);
            uint is0 = (pair & 3u) << 1u;
            uint is1 = is0 | 1u;
            uint sb0 = pair << 1u;
            uint sb1 = sb0 | 1u;

            float ds0, ms0, ds1, ms1;
            uvec4 lo0, lo1, hi0, hi1;
            load_q4k_pair(W, W4, WH, blk, is0, is1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);

            a0.x += dot_tok1(X, xb +  0u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a0.y += dot_tok1(X, xb +  1u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a0.z += dot_tok1(X, xb +  2u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a0.w += dot_tok1(X, xb +  3u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a1.x += dot_tok1(X, xb +  4u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a1.y += dot_tok1(X, xb +  5u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a1.z += dot_tok1(X, xb +  6u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a1.w += dot_tok1(X, xb +  7u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a2.x += dot_tok1(X, xb +  8u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a2.y += dot_tok1(X, xb +  9u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a2.z += dot_tok1(X, xb + 10u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a2.w += dot_tok1(X, xb + 11u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a3.x += dot_tok1(X, xb + 12u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a3.y += dot_tok1(X, xb + 13u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a3.z += dot_tok1(X, xb + 14u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
            a3.w += dot_tok1(X, xb + 15u * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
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

    for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
        uint blk = w_row0 + (pair >> 2u);
        uint is0 = (pair & 3u) << 1u;
        uint is1 = is0 | 1u;
        uint sb0 = pair << 1u;
        uint sb1 = sb0 | 1u;

        float ds0, ms0, ds1, ms1;
        uvec4 lo0, lo1, hi0, hi1;
        load_q4k_pair(W, W4, WH, blk, is0, is1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);

        for (uint m = 0u; m < m_cnt; ++m) {
            acc[m] += dot_tok1(X, xb + m * n_sb, sb0, sb1, ds0, ms0, ds1, ms1, lo0, lo1, hi0, hi1);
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
