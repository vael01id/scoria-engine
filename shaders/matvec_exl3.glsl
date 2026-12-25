#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#include "common_bda.glsl"

/* Standalone pure-Vulkan EXL3 mul1 GEMV (RDNA2 Wave32, FP16_EXACT).
 * Supports BITS2 = 2*bpw in {4, 5, 6, 7, 8, 10, 12, 16} (2.0..8.0 bpw), BATCH_M in {1, 2, 4}.
 *
 * Specialization constants:
 *   OP      = 0: Pre-transform x[M, K] -> (* suh FP16[K]) -> H128 -> x_h[M, K]
 *   OP      = 1: EXL3 mul1 GEMV + fused H128 * svh * scale -> y[M, N]
 *   BITS2   = 2 * bpw in {4, 5, 6, 7, 8, 10, 12, 16}
 *   BATCH_M = 1, 2, or 4
 *   N_WAVES = 1 or 2 (K_WAVES = 4 / N_WAVES, TILES_W = 8 / N_WAVES)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint OP      = 1u;
layout(constant_id = 1) const uint BITS2   = 6u;
layout(constant_id = 2) const uint BATCH_M = 1u;
layout(constant_id = 3) const uint N_WAVES = 1u;

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer F32Vec2Buf {
    vec2 d[];
};

layout(push_constant) uniform Push {
    uint64_t a_bda;    /* OP=0: x FP32[M, K];   OP=1: trellis */
    uint64_t b_bda;    /* OP=0: 0;              OP=1: x_h FP32[M, K] */
    uint64_t s_bda;    /* OP=0: suh FP16[K];    OP=1: svh FP16[N] */
    uint64_t out_bda;  /* OP=0: x_h FP32[M, K]; OP=1: y FP32[M, N] */
    uint     K;
    uint     N;        /* OP=0: M;              OP=1: N */
    uint     flags;    /* OP=1: bit0=accum */
    float    scale;
} pc;

const float HAD128_INV = 0.08838834764831845;
const uint  K_WAVES    = 4u / N_WAVES;
const uint  TILES_W    = 8u / N_WAVES;
const uint  TILE_U32   = 4u * BITS2;

shared float s_red[4][128];
shared uint  s_tile[4][256]; /* max 4 tiles * 64 u32 (8.0 bpw) = 256 u32/wave */

uint wrap_w(uint i, uint words) {
    return i >= words ? (i - words) : i;
}

uint mul1_hash(uint w) {
    return (w & 0xFFFFu) * 0x83DCD12Du;
}

void had128_wave(inout vec4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    [[unroll]] for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        bool hi = (lane & mask) != 0u;
        vec4 p4 = subgroupShuffleXor(v, mask);
        v = hi ? (p4 - v) : (v + p4);
    }
    v *= HAD128_INV;
}

vec2 decode_mul1_fp16_pair(uint w0, uint w1) {
    uint s0 = dotPacked4x8EXT(mul1_hash(w0), 0x01010101u) + 0x6400u;
    uint s1 = dotPacked4x8EXT(mul1_hash(w1), 0x01010101u) + 0x6400u;
    f16vec2 h = f16vec2(uint16BitsToFloat16(uint16_t(s0)), uint16BitsToFloat16(uint16_t(s1)));
    const f16vec2 k_inv  = f16vec2(uint16BitsToFloat16(uint16_t(0x1EEEu)));
    const f16vec2 k_bias = f16vec2(uint16BitsToFloat16(uint16_t(0xC931u)));
    return vec2(fma(h, k_inv, k_bias));
}

void acc_tile(
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    vec4 x0123[BATCH_M],
    inout vec2 acc[BATCH_M]
) {
    vec2 f01 = decode_mul1_fp16_pair(w0, w1);
    vec2 f23 = decode_mul1_fp16_pair(w2, w3);
    vec2 f45 = decode_mul1_fp16_pair(w4, w5);
    vec2 f67 = decode_mul1_fp16_pair(w6, w7);
    [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
        vec4 xv = x0123[tm];
        acc[tm].x = fma(f01.x, xv.x, acc[tm].x);
        acc[tm].x = fma(f01.y, xv.y, acc[tm].x);
        acc[tm].x = fma(f23.x, xv.z, acc[tm].x);
        acc[tm].x = fma(f23.y, xv.w, acc[tm].x);
        acc[tm].y = fma(f45.x, xv.x, acc[tm].y);
        acc[tm].y = fma(f45.y, xv.y, acc[tm].y);
        acc[tm].y = fma(f67.x, xv.z, acc[tm].y);
        acc[tm].y = fma(f67.y, xv.w, acc[tm].y);
    }
}

void main() {
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    if (OP == 0u) {
        uint tm   = gl_WorkGroupID.x;
        uint nblk = pc.K >> 7u;
        F32Vec4Buf X   = F32Vec4Buf(pc.a_bda + uint64_t(tm) * uint64_t(pc.K) * 4ul);
        U32Vec2Buf SUH = U32Vec2Buf(pc.s_bda);
        F32Vec4Buf O   = F32Vec4Buf(pc.out_bda + uint64_t(tm) * uint64_t(pc.K) * 4ul);
        for (uint blk = sg; blk < nblk; blk += 4u) {
            uint qidx = blk * 32u + lane;
            uvec2 sp = SUH.d[qidx];
            vec4 v = X.d[qidx] * vec4(unpackHalf2x16(sp.x), unpackHalf2x16(sp.y));
            had128_wave(v, lane);
            O.d[qidx] = v;
        }
        return;
    }

    uint nWave  = sg & (N_WAVES - 1u);
    uint kWave  = sg / N_WAVES;
    uint nb0    = gl_WorkGroupID.x * 8u;
    uint nbWave = nb0 + nWave * TILES_W;
    uint KT     = pc.K >> 4u;
    uint NT     = pc.N >> 4u;
    uint m      = lane & 3u;
    uint col0   = lane >> 2u;

    uint k2_i1 = 0u, k2_i0 = 0u, k2_sh = 0u;
    if (BITS2 == 4u) {
        k2_i1 = lane >> 1u;
        k2_i0 = (k2_i1 + 15u) & 15u;
        k2_sh = ((lane & 1u) == 0u) ? 16u : 0u;
    }
    uint k3_i0 = 0u, k3_i2 = 0u, k3_s2 = 0u;
    if (BITS2 == 6u) {
        uint t0 = lane << 3u;
        uint b1 = (t0 + 257u) * 3u;
        k3_i0 = wrap_w((b1 - 16u) >> 5u, 24u);
        k3_i2 = wrap_w((b1 + 20u) >> 5u, 24u);
        k3_s2 = (0u - (b1 + 21u)) & 31u;
    }
    uint hf_lo7 = 0u, hf_hi7 = 0u, hf_s7 = 0u;
    uint hf_lo3 = 0u, hf_hi3 = 0u, hf_s3 = 0u;
    if (BITS2 == 5u || BITS2 == 7u) {
        const uint KA    = BITS2 >> 1u;
        const uint WORDS = 4u * BITS2;
        const uint GSPAN = 18u + 3u * KA;
        uint e7 = (lane * 4u + 4u + 128u) * BITS2;
        uint e3 = e7 - 2u * BITS2;
        hf_hi7 = wrap_w((e7 - 1u) >> 5u, WORDS);
        hf_lo7 = wrap_w((e7 - GSPAN) >> 5u, WORDS);
        hf_s7  = (0u - e7) & 31u;
        hf_hi3 = wrap_w((e3 - 1u) >> 5u, WORDS);
        hf_lo3 = wrap_w((e3 - GSPAN) >> 5u, WORDS);
        hf_s3  = (0u - e3) & 31u;
    }
    uint k5_idx0 = 0u, k5_idx1 = 0u, k5_idx2 = 0u, k5_sh = 0u;
    if (BITS2 == 10u) {
        uint t0 = lane << 3u;
        uint b0 = (t0 + 257u) * 5u - 16u;
        uint b2 = b0 + 51u;
        uint iend = wrap_w((b2 - 1u) >> 5u, 40u);
        k5_idx2 = iend;
        k5_idx1 = (iend == 0u) ? 39u : (iend - 1u);
        k5_idx0 = (k5_idx1 == 0u) ? 39u : (k5_idx1 - 1u);
        k5_sh   = (0u - b2) & 31u;
    }
    uint shuf4  = (lane + 31u) & 31u;
    uint clampL = min(lane, TILE_U32 - 1u);

    vec2 acc[TILES_W][BATCH_M];
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni)
        [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm)
            acc[ni][tm] = vec2(0.0);

    for (uint kt = kWave; kt < KT; kt += K_WAVES) {
        vec4 x0123[BATCH_M];
        [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
            F32Vec2Buf X2 = F32Vec2Buf(pc.b_bda + (uint64_t(tm) * uint64_t(pc.K) + uint64_t(kt * 16u)) * 4ul);
            x0123[tm] = vec4(X2.d[m], X2.d[m + 4u]);
        }
        uint64_t rowTileBase = pc.a_bda + uint64_t((kt * NT + nbWave) * TILE_U32) * 4ul;

        if (BITS2 == 8u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tb[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tb[ni] = T.d[ni * 32u + lane];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint b = tb[ni];
                uint a = subgroupShuffle(b, shuf4);
                uint s = (b >> 20u) | (a << 12u);
                acc_tile((s >> 8u) & 0xFFFFu, (s >> 4u) & 0xFFFFu, s & 0xFFFFu, b >> 16u,
                         (b >> 12u) & 0xFFFFu, (b >> 8u) & 0xFFFFu, (b >> 4u) & 0xFFFFu, b & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 6u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * 24u + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a = subgroupShuffle(tw[ni], k3_i0);
                uint b = subgroupShuffle(tw[ni], k3_i2);
                uint64_t m64 = (uint64_t(a) << 32ul) | uint64_t(b);
                uint t7 = uint(m64 >> k3_s2);
                uint t3 = uint(m64 >> (k3_s2 + 12u));
                acc_tile((t3 >> 9u) & 0xFFFFu, (t3 >> 6u) & 0xFFFFu, (t3 >> 3u) & 0xFFFFu, t3 & 0xFFFFu,
                         (t7 >> 9u) & 0xFFFFu, (t7 >> 6u) & 0xFFFFu, (t7 >> 3u) & 0xFFFFu, t7 & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 4u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * 16u + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a = subgroupShuffle(tw[ni], k2_i0);
                uint b = subgroupShuffle(tw[ni], k2_i1);
                uint u = uint(((uint64_t(a) << 32ul) | uint64_t(b)) >> k2_sh);
                acc_tile((u >> 14u) & 0xFFFFu, (u >> 12u) & 0xFFFFu, (u >> 10u) & 0xFFFFu, (u >> 8u) & 0xFFFFu,
                         (u >> 6u) & 0xFFFFu,  (u >> 4u) & 0xFFFFu,  (u >> 2u) & 0xFFFFu,  u & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 5u || BITS2 == 7u) {
            const uint KA = BITS2 >> 1u;
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * TILE_U32 + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a7 = subgroupShuffle(tw[ni], hf_lo7);
                uint b7 = subgroupShuffle(tw[ni], hf_hi7);
                uint t7 = uint(((uint64_t(a7) << 32ul) | uint64_t(b7)) >> hf_s7);
                uint a3 = subgroupShuffle(tw[ni], hf_lo3);
                uint b3 = subgroupShuffle(tw[ni], hf_hi3);
                uint t3 = uint(((uint64_t(a3) << 32ul) | uint64_t(b3)) >> hf_s3);
                acc_tile((t3 >> (3u * KA + 2u)) & 0xFFFFu, (t3 >> (2u * KA + 1u)) & 0xFFFFu,
                         (t3 >> (KA + 1u)) & 0xFFFFu, t3 & 0xFFFFu,
                         (t7 >> (3u * KA + 2u)) & 0xFFFFu, (t7 >> (2u * KA + 1u)) & 0xFFFFu,
                         (t7 >> (KA + 1u)) & 0xFFFFu, t7 & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 10u) {
            const uint GRP_T = (TILES_W >= 4u) ? 4u : TILES_W;
            const uint GRPS  = TILES_W / GRP_T;
            const uint GRP_W = GRP_T * 40u;
            const uint LOADS = (GRP_W + 31u) >> 5u;
            [[unroll]] for (uint grp = 0u; grp < GRPS; ++grp) {
                U32Buf T = U32Buf(rowTileBase + uint64_t(grp * GRP_W) * 4ul);
                [[unroll]] for (uint u = 0u; u < LOADS; ++u) {
                    uint idx = u * 32u + lane;
                    if (idx < GRP_W) s_tile[sg][idx] = T.d[idx];
                }
                subgroupMemoryBarrierShared();
                [[unroll]] for (uint ti = 0u; ti < GRP_T; ++ti) {
                    uint bo = ti * 40u;
                    uint u0 = s_tile[sg][bo + k5_idx0];
                    uint u1 = s_tile[sg][bo + k5_idx1];
                    uint u2 = s_tile[sg][bo + k5_idx2];
                    uint lo  = uint(((uint64_t(u1) << 32ul) | uint64_t(u2)) >> k5_sh);
                    uint mid = uint(((uint64_t(u0) << 32ul) | uint64_t(u1)) >> k5_sh);
                    uint m0  = (lo >> 20u) | (mid << 12u);
                    acc_tile((m0 >> 15u) & 0xFFFFu, (m0 >> 10u) & 0xFFFFu, (m0 >> 5u) & 0xFFFFu, m0 & 0xFFFFu,
                             (lo >> 15u) & 0xFFFFu, (lo >> 10u) & 0xFFFFu, (lo >> 5u) & 0xFFFFu, lo & 0xFFFFu,
                             x0123, acc[grp * GRP_T + ti]);
                }
            }
        } else {
            /* Generic integer bits in {6, 8} (BITS2 in {12, 16}) via LDS */
            const uint K_INT = BITS2 >> 1u;
            const uint WORDS = TILE_U32;
            const uint GRP_T = (TILES_W >= 4u) ? 4u : TILES_W;
            const uint GRPS  = TILES_W / GRP_T;
            const uint GRP_W = GRP_T * WORDS;
            const uint LOADS = (GRP_W + 31u) >> 5u;
            [[unroll]] for (uint grp = 0u; grp < GRPS; ++grp) {
                U32Buf T = U32Buf(rowTileBase + uint64_t(grp * GRP_W) * 4ul);
                [[unroll]] for (uint u = 0u; u < LOADS; ++u) {
                    uint idx = u * 32u + lane;
                    if (idx < GRP_W) s_tile[sg][idx] = T.d[idx];
                }
                subgroupMemoryBarrierShared();
                [[unroll]] for (uint ti = 0u; ti < GRP_T; ++ti) {
                    uint bo = ti * WORDS;
                    uint ws[8];
                    [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                        uint rp = lane * 8u + j;
                        uint b1 = (rp + 257u) * K_INT;
                        uint b0 = b1 - 16u;
                        uint i0 = wrap_w(b0 >> 5u, WORDS);
                        uint i1 = wrap_w((b1 - 1u) >> 5u, WORDS);
                        uint sh = (0u - b1) & 31u;
                        uint a = s_tile[sg][bo + i0];
                        uint b = s_tile[sg][bo + i1];
                        ws[j] = uint(((uint64_t(a) << 32ul) | uint64_t(b)) >> sh) & 0xFFFFu;
                    }
                    acc_tile(ws[0], ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], x0123, acc[grp * GRP_T + ti]);
                }
            }
        }
    }

    U32Vec2Buf SV = U32Vec2Buf(pc.s_bda + uint64_t(nb0 * 16u) * 2ul);
    uvec2 svp = (sg == 0u) ? SV.d[lane] : uvec2(0u);
    vec4  sv  = (sg == 0u) ? (vec4(unpackHalf2x16(svp.x), unpackHalf2x16(svp.y)) * pc.scale) : vec4(0.0);

    uint colBase = nWave * TILES_W * 16u;
    [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
        if (tm > 0u) barrier();
        [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
            vec2 v = acc[ni][tm];
            v += subgroupShuffleXor(v, 1u);
            v += subgroupShuffleXor(v, 2u);
            if (m == 0u) {
                s_red[kWave][colBase + ni * 16u + col0]      = v.x;
                s_red[kWave][colBase + ni * 16u + col0 + 8u] = v.y;
            }
        }
        barrier();
        if (sg == 0u) {
            uint base4 = lane * 4u;
            vec4 v = vec4(0.0);
            [[unroll]] for (uint w = 0u; w < K_WAVES; ++w)
                v += vec4(s_red[w][base4], s_red[w][base4 + 1u], s_red[w][base4 + 2u], s_red[w][base4 + 3u]);
            had128_wave(v, lane);
            v *= sv;
            F32Vec4Buf OUT = F32Vec4Buf(pc.out_bda + (uint64_t(tm) * uint64_t(pc.N) + uint64_t(nb0 * 16u)) * 4ul);
            if ((pc.flags & 1u) != 0u) OUT.d[lane] += v;
            else                       OUT.d[lane]  = v;
        }
    }
}
