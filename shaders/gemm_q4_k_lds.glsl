#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Single-Iteration Weight-Stationary 2-Row/Wave uvec2-LDS-Streaming Q4_K x Q8_1 GEMM (P3-5).
 * Requires n_pairs == gl_SubgroupSize:
 *   K == 2048 (Wave32, 8 subgroups/WG, 16 rows/WG, tile_t = 8 tokens/tile in 18 KiB LDS)
 *   K == 4096 (Wave64, 4 subgroups/WG,  8 rows/WG, tile_t = 4 tokens/tile in 18 KiB LDS)
 * Unpacks lo/hi nibbles ONCE outside the token loop and reads X as 9 x uvec2 (ds_read_b64) per
 * nibble-pair (stride 9 is odd -> 0 LDS bank conflicts, 0 address-swizzle VALU overhead!).
 * Bit-exact (0.0000e+00) with matvec_q4_k.glsl.
 * Dispatch: gx = ceil(N / ((256 / sg_sz) * 2)), gy = 1, gz = 1.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 3) const uint SOA_Q4K = 0u;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ4_K [N, K/256] */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] (16B-aligned) */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;     /* 2048 (W32) or 4096 (W64) */
    uint     M;     /* 1..64 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

/* 2304 uvec2 = 18.0 KiB LDS (3 WGs/CU on RDNA 2): 8 toks @ K=2048 or 4 toks @ K=4096 */
shared uvec2 s_x2[2304];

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

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg    = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;

    uint n_sb  = pc.K >> 5u; /* 64 or 128 */
    uint n_blk = pc.K >> 8u; /* 8 or 16 */
    uint rows_per_wg = gl_NumSubgroups * 2u;
    uint row0  = gl_WorkGroupID.x * rows_per_wg + sg * 2u;
    bool has0  = row0 < pc.N;
    bool has1  = (row0 + 1u) < pc.N;
    uint r0    = has0 ? row0 : 0u;
    uint r1    = has1 ? (row0 + 1u) : r0;

    BlockQ4_KBuf    W  = BlockQ4_KBuf(pc.w_bda);
    U32Vec4Buf      W4 = U32Vec4Buf(pc.w_bda);
    BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(pc.w_bda + uint64_t(pc.pad) * uint64_t(n_blk) * 16ul);
    U32Vec4Buf      X4 = U32Vec4Buf(pc.x_bda);
    F32Buf          Y  = F32Buf(pc.y_bda);

    uint blk_off = lane >> 2u;
    uint is0     = (lane & 3u) << 1u;
    uint is1     = is0 | 1u;

    float ds0_0 = 0.0, ms0_0 = 0.0, ds1_0 = 0.0, ms1_0 = 0.0;
    uvec4 lo0_0 = uvec4(0u), lo1_0 = uvec4(0u), hi0_0 = uvec4(0u), hi1_0 = uvec4(0u);
    float ds0_1 = 0.0, ms0_1 = 0.0, ds1_1 = 0.0, ms1_1 = 0.0;
    uvec4 lo0_1 = uvec4(0u), lo1_1 = uvec4(0u), hi0_1 = uvec4(0u), hi1_1 = uvec4(0u);

    if (has0) {
        load_q4k_pair(W, W4, WH, r0 * n_blk + blk_off, is0, is1,
                      ds0_0, ms0_0, ds1_0, ms1_0, lo0_0, lo1_0, hi0_0, hi1_0);
        if (has1) {
            load_q4k_pair(W, W4, WH, r1 * n_blk + blk_off, is0, is1,
                          ds0_1, ms0_1, ds1_1, ms1_1, lo0_1, lo1_1, hi0_1, hi1_1);
        }
    }

    uint tile_t  = (sg_sz == 32u) ? 8u : 4u;
    uint tok_u2  = (n_sb * 9u) >> 1u; /* 288 or 576 uvec2/token */
    uint pair_u2 = lane * 9u;         /* odd stride 9 -> 0 bank conflicts on ds_read_b64! */
    float sc     = pc.scale;

    for (uint m0 = 0u; m0 < pc.M; m0 += tile_t) {
        uint m_cnt   = min(tile_t, pc.M - m0);
        uint n_v4    = (m_cnt * tok_u2) >> 1u;
        uint x4_base = (m0 * tok_u2) >> 1u;
        for (uint i = tid; i < n_v4; i += 256u) {
            uvec4 v = X4.d[x4_base + i];
            uint dst = i << 1u;
            s_x2[dst]      = v.xy;
            s_x2[dst + 1u] = v.zw;
        }
        barrier();

        if (has0) {
            for (uint tm0 = 0u; tm0 < m_cnt; tm0 += 4u) {
                uint rem = m_cnt - tm0;
                if (rem >= 4u) {
                    vec4 acc0 = vec4(0.0), acc1 = vec4(0.0);
                    #define Q4_LDS_STEP(k, c0, c1) { \
                        uint b = (tm0 + (k)) * tok_u2 + pair_u2; \
                        uvec2 w0 = s_x2[b + 0u], w1 = s_x2[b + 1u], w2 = s_x2[b + 2u], w3 = s_x2[b + 3u], w4 = s_x2[b + 4u]; \
                        vec2 dl = unpackHalf2x16(w0.x); \
                        int q0 = int(w0.y), q1 = int(w1.x), q2 = int(w1.y), q3 = int(w2.x); \
                        int q4 = int(w2.y), q5 = int(w3.x), q6 = int(w3.y), q7 = int(w4.x); \
                        int d0l = dotPacked4x8EXT(int(lo0_0.x), q0) + dotPacked4x8EXT(int(lo0_0.y), q1) \
                                + dotPacked4x8EXT(int(lo0_0.z), q2) + dotPacked4x8EXT(int(lo0_0.w), q3) \
                                + dotPacked4x8EXT(int(lo1_0.x), q4) + dotPacked4x8EXT(int(lo1_0.y), q5) \
                                + dotPacked4x8EXT(int(lo1_0.z), q6) + dotPacked4x8EXT(int(lo1_0.w), q7); \
                        int d1l = dotPacked4x8EXT(int(lo0_1.x), q0) + dotPacked4x8EXT(int(lo0_1.y), q1) \
                                + dotPacked4x8EXT(int(lo0_1.z), q2) + dotPacked4x8EXT(int(lo0_1.w), q3) \
                                + dotPacked4x8EXT(int(lo1_1.x), q4) + dotPacked4x8EXT(int(lo1_1.y), q5) \
                                + dotPacked4x8EXT(int(lo1_1.z), q6) + dotPacked4x8EXT(int(lo1_1.w), q7); \
                        float t0l = ds0_0 * dl.x * float(d0l) - ms0_0 * dl.y; \
                        float t1l = ds0_1 * dl.x * float(d1l) - ms0_1 * dl.y; \
                        uvec2 w5 = s_x2[b + 5u], w6 = s_x2[b + 6u], w7 = s_x2[b + 7u], w8 = s_x2[b + 8u]; \
                        vec2 dh = unpackHalf2x16(w4.y); \
                        q0 = int(w5.x); q1 = int(w5.y); q2 = int(w6.x); q3 = int(w6.y); \
                        q4 = int(w7.x); q5 = int(w7.y); q6 = int(w8.x); q7 = int(w8.y); \
                        int d0h = dotPacked4x8EXT(int(hi0_0.x), q0) + dotPacked4x8EXT(int(hi0_0.y), q1) \
                                + dotPacked4x8EXT(int(hi0_0.z), q2) + dotPacked4x8EXT(int(hi0_0.w), q3) \
                                + dotPacked4x8EXT(int(hi1_0.x), q4) + dotPacked4x8EXT(int(hi1_0.y), q5) \
                                + dotPacked4x8EXT(int(hi1_0.z), q6) + dotPacked4x8EXT(int(hi1_0.w), q7); \
                        int d1h = dotPacked4x8EXT(int(hi0_1.x), q0) + dotPacked4x8EXT(int(hi0_1.y), q1) \
                                + dotPacked4x8EXT(int(hi0_1.z), q2) + dotPacked4x8EXT(int(hi0_1.w), q3) \
                                + dotPacked4x8EXT(int(hi1_1.x), q4) + dotPacked4x8EXT(int(hi1_1.y), q5) \
                                + dotPacked4x8EXT(int(hi1_1.z), q6) + dotPacked4x8EXT(int(hi1_1.w), q7); \
                        c0 = t0l + (ds1_0 * dh.x * float(d0h) - ms1_0 * dh.y); \
                        c1 = t1l + (ds1_1 * dh.x * float(d1h) - ms1_1 * dh.y); \
                    }
                    Q4_LDS_STEP(0u, acc0.x, acc1.x)
                    Q4_LDS_STEP(1u, acc0.y, acc1.y)
                    Q4_LDS_STEP(2u, acc0.z, acc1.z)
                    Q4_LDS_STEP(3u, acc0.w, acc1.w)
                    #undef Q4_LDS_STEP
                    acc0 = vec4(subgroupAdd(acc0.x), subgroupAdd(acc0.y), subgroupAdd(acc0.z), subgroupAdd(acc0.w));
                    acc1 = vec4(subgroupAdd(acc1.x), subgroupAdd(acc1.y), subgroupAdd(acc1.z), subgroupAdd(acc1.w));
                    if (subgroupElect()) {
                        uint ym = m0 + tm0;
                        if (pc.accum != 0u) {
                            Y.d[(ym + 0u) * pc.N + row0] += acc0.x * sc; Y.d[(ym + 1u) * pc.N + row0] += acc0.y * sc;
                            Y.d[(ym + 2u) * pc.N + row0] += acc0.z * sc; Y.d[(ym + 3u) * pc.N + row0] += acc0.w * sc;
                            if (has1) {
                                Y.d[(ym + 0u) * pc.N + row0 + 1u] += acc1.x * sc; Y.d[(ym + 1u) * pc.N + row0 + 1u] += acc1.y * sc;
                                Y.d[(ym + 2u) * pc.N + row0 + 1u] += acc1.z * sc; Y.d[(ym + 3u) * pc.N + row0 + 1u] += acc1.w * sc;
                            }
                        } else {
                            Y.d[(ym + 0u) * pc.N + row0] = acc0.x * sc; Y.d[(ym + 1u) * pc.N + row0] = acc0.y * sc;
                            Y.d[(ym + 2u) * pc.N + row0] = acc0.z * sc; Y.d[(ym + 3u) * pc.N + row0] = acc0.w * sc;
                            if (has1) {
                                Y.d[(ym + 0u) * pc.N + row0 + 1u] = acc1.x * sc; Y.d[(ym + 1u) * pc.N + row0 + 1u] = acc1.y * sc;
                                Y.d[(ym + 2u) * pc.N + row0 + 1u] = acc1.z * sc; Y.d[(ym + 3u) * pc.N + row0 + 1u] = acc1.w * sc;
                            }
                        }
                    }
                } else {
                    for (uint tm = tm0; tm < m_cnt; ++tm) {
                        uint b = tm * tok_u2 + pair_u2;
                        uvec2 w0 = s_x2[b + 0u], w1 = s_x2[b + 1u], w2 = s_x2[b + 2u], w3 = s_x2[b + 3u], w4 = s_x2[b + 4u];
                        vec2 dl = unpackHalf2x16(w0.x);
                        int q0 = int(w0.y), q1 = int(w1.x), q2 = int(w1.y), q3 = int(w2.x);
                        int q4 = int(w2.y), q5 = int(w3.x), q6 = int(w3.y), q7 = int(w4.x);

                        int d0l = dotPacked4x8EXT(int(lo0_0.x), q0) + dotPacked4x8EXT(int(lo0_0.y), q1)
                                + dotPacked4x8EXT(int(lo0_0.z), q2) + dotPacked4x8EXT(int(lo0_0.w), q3)
                                + dotPacked4x8EXT(int(lo1_0.x), q4) + dotPacked4x8EXT(int(lo1_0.y), q5)
                                + dotPacked4x8EXT(int(lo1_0.z), q6) + dotPacked4x8EXT(int(lo1_0.w), q7);
                        int d1l = dotPacked4x8EXT(int(lo0_1.x), q0) + dotPacked4x8EXT(int(lo0_1.y), q1)
                                + dotPacked4x8EXT(int(lo0_1.z), q2) + dotPacked4x8EXT(int(lo0_1.w), q3)
                                + dotPacked4x8EXT(int(lo1_1.x), q4) + dotPacked4x8EXT(int(lo1_1.y), q5)
                                + dotPacked4x8EXT(int(lo1_1.z), q6) + dotPacked4x8EXT(int(lo1_1.w), q7);
                        float t0l = ds0_0 * dl.x * float(d0l) - ms0_0 * dl.y;
                        float t1l = ds0_1 * dl.x * float(d1l) - ms0_1 * dl.y;

                        uvec2 w5 = s_x2[b + 5u], w6 = s_x2[b + 6u], w7 = s_x2[b + 7u], w8 = s_x2[b + 8u];
                        vec2 dh = unpackHalf2x16(w4.y);
                        q0 = int(w5.x); q1 = int(w5.y); q2 = int(w6.x); q3 = int(w6.y);
                        q4 = int(w7.x); q5 = int(w7.y); q6 = int(w8.x); q7 = int(w8.y);

                        int d0h = dotPacked4x8EXT(int(hi0_0.x), q0) + dotPacked4x8EXT(int(hi0_0.y), q1)
                                + dotPacked4x8EXT(int(hi0_0.z), q2) + dotPacked4x8EXT(int(hi0_0.w), q3)
                                + dotPacked4x8EXT(int(hi1_0.x), q4) + dotPacked4x8EXT(int(hi1_0.y), q5)
                                + dotPacked4x8EXT(int(hi1_0.z), q6) + dotPacked4x8EXT(int(hi1_0.w), q7);
                        int d1h = dotPacked4x8EXT(int(hi0_1.x), q0) + dotPacked4x8EXT(int(hi0_1.y), q1)
                                + dotPacked4x8EXT(int(hi0_1.z), q2) + dotPacked4x8EXT(int(hi0_1.w), q3)
                                + dotPacked4x8EXT(int(hi1_1.x), q4) + dotPacked4x8EXT(int(hi1_1.y), q5)
                                + dotPacked4x8EXT(int(hi1_1.z), q6) + dotPacked4x8EXT(int(hi1_1.w), q7);

                        float sum0 = subgroupAdd(t0l + (ds1_0 * dh.x * float(d0h) - ms1_0 * dh.y));
                        float sum1 = subgroupAdd(t1l + (ds1_1 * dh.x * float(d1h) - ms1_1 * dh.y));
                        if (subgroupElect()) {
                            uint yb = (m0 + tm) * pc.N;
                            if (pc.accum != 0u) {
                                Y.d[yb + row0] += sum0 * sc;
                                if (has1) Y.d[yb + row0 + 1u] += sum1 * sc;
                            } else {
                                Y.d[yb + row0] = sum0 * sc;
                                if (has1) Y.d[yb + row0 + 1u] = sum1 * sc;
                            }
                        }
                    }
                }
            }
        }
        if (m0 + tile_t < pc.M) barrier();
    }
}
